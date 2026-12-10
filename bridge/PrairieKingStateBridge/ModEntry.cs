using System.Diagnostics;
using System.IO.Pipes;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using StardewModdingAPI;
using StardewModdingAPI.Events;
using StardewValley;
using StardewValley.Minigames;
using PrairieKingNative;

namespace PrairieKingStateBridge;

// Read-only provider: this assembly contains no input injection, field writes, game
// patches, save writes, network listener or method invocation through reflection.
public sealed class ModEntry : Mod
{
    private const string PipeName = "PrairieKing.ReadOnlyState.v3";
    private readonly string instance = Guid.NewGuid().ToString("N");
    private AbigailGame? previousGame;
    private long encounter;
    private bool terminalSeen;
    private bool wasMenu;
    private long battleTicks;
    private readonly CancellationTokenSource stop = new();
    private readonly Channel<string> updates = Channel.CreateBounded<string>(new BoundedChannelOptions(1) {
        SingleWriter = true, SingleReader = true, FullMode = BoundedChannelFullMode.DropOldest,
        AllowSynchronousContinuations = false
    });
    private long sequence;
    private string lastStatus = "";
    private DateTime nextReport;

    public override void Entry(IModHelper helper)
    {
        helper.Events.GameLoop.UpdateTicked += OnTick;
        AppDomain.CurrentDomain.ProcessExit += (_, _) => stop.Cancel();
        _ = Task.Run(Serve);
        Monitor.Log("Read-only bridge loaded. No keyboard output is enabled.", LogLevel.Info);
    }

    private void OnTick(object? sender, UpdateTickedEventArgs e)
    {
        long started = Stopwatch.GetTimestamp();
        try
        {
            var game = Game1.currentMinigame as AbigailGame;
            bool active = game != null;
            object packet;
            string status;
            if (!active || game == null)
            {
                previousGame = null;
                packet = new { protocol = 3, instance, sequence = ++sequence, pid = Environment.ProcessId,
                    stamp = started, frequency = Stopwatch.Frequency, active = false, read_only = true };
                status = "Waiting for Journey of the Prairie King.";
            }
            else
            {
                float x = game.playerPosition.X, y = game.playerPosition.Y;
                bool terminal = AbigailGame.gameOver || AbigailGame.endCutscene || game.quit;
                if (!ReferenceEquals(previousGame, game) || (terminalSeen && !terminal)
                    || (wasMenu && !AbigailGame.onStartMenu))
                { previousGame = game; encounter++; terminalSeen = false; battleTicks = 0; }
                terminalSeen |= terminal;
                wasMenu = AbigailGame.onStartMenu;
                bool player = float.IsFinite(x) && float.IsFinite(y);
                int tile = (int)AbigailGame.TileSize;
                var enemies = AbigailGame.monsters.Take(513).Select(item => new {
                    id = RuntimeHelpers.GetHashCode(item), x = item.position.X, y = item.position.Y, width = item.position.Width,
                    height = item.position.Height, kind = item.type, health = item.health }).ToArray();
                var enemyBullets = AbigailGame.enemyBullets.Take(513).Select(item => new {
                    id = RuntimeHelpers.GetHashCode(item), x = item.position.X, y = item.position.Y,
                    motion_x_per_tick = item.motion.X, motion_y_per_tick = item.motion.Y }).ToArray();
                var pickups = AbigailGame.powerups.Take(513).Select(item => new {
                    id = RuntimeHelpers.GetHashCode(item), x = item.position.X, y = item.position.Y, kind = item.which,
                    coin_value = item.which == AbigailGame.coin1 ? 1 : item.which == AbigailGame.coin5 ? 5 : 0 }).ToArray();
                bool enemiesSupported = enemies.Length <= 512;
                bool bulletsSupported = enemyBullets.Length <= 512;
                bool pickupsSupported = pickups.Length <= 512;
                var guidance = RuleSnapshot.Capture(game);
                var blocked = guidance.blocked;
                var shotBlocked = guidance.shot_blocked;
                string phase = guidance.phase;
                object? exit = guidance.exit;
                var transitObstacles = guidance.transit_obstacles;
                bool mapSupported = AbigailGame.map != null
                    && AbigailGame.map.GetLength(0) == AbigailGame.mapWidth
                    && AbigailGame.map.GetLength(1) == AbigailGame.mapHeight;
                bool battle = player && tile > 0 && phase == "battle";
                if (battle) battleTicks++;
                // Read-only actor features. No call to game tick, reset or input methods.
                var ownBullets = game.bullets.Take(513).Select(item => new {
                    id = RuntimeHelpers.GetHashCode(item), x = item.position.X, y = item.position.Y,
                    motion_x_per_tick = item.motion.X, motion_y_per_tick = item.motion.Y }).ToArray();
                var bounds = game.playerBoundingBox;
                packet = new { protocol = 3, instance, encounter, sequence = ++sequence, pid = Environment.ProcessId,
                    stamp = started, frequency = Stopwatch.Frequency, active = true,
                    read_only = true, // This provider never authorizes or sends input. The Python UI owns consent.
                    player = player ? new { x = bounds.X, y = bounds.Y, width = bounds.Width, height = bounds.Height,
                        sprite_x = x, sprite_y = y } : null,
                    phase, exit, transit_obstacles = transitObstacles,
                    level = new { world = AbigailGame.world, wave = AbigailGame.whichWave },
                    combat = guidance.combat,
                    shot_blocked = shotBlocked,
                    policy_state = new { battle_elapsed_seconds = battleTicks / 60.0,
                        loot_phase = AbigailGame.waveTimer <= 0 && enemies.Length == 0,
                        own_bullets = ownBullets },
                    native = NativeSnapshot.Capture(game, battleTicks),
                    own_bullet_count = game.bullets.Count, enemies, enemy_bullets = enemyBullets, pickups, blocked,
                    capabilities = new { player, enemies = enemiesSupported, enemy_bullets = bulletsSupported,
                        pickups = pickupsSupported, map = mapSupported, coin_types_verified = true },
                    world = new { tile, width = AbigailGame.mapWidth * tile, height = AbigailGame.mapHeight * tile },
                    flags = new { menu = AbigailGame.onStartMenu, over = AbigailGame.gameOver,
                        restart = game.gamerestartTimer, battle },
                    read_ms = (Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency };
                status = $"Read-only state: phase={phase}, world={AbigailGame.world}, wave={AbigailGame.whichWave}, player={player}, enemies={enemies.Length} ({enemiesSupported}), "
                    + $"bullets={enemyBullets.Length} ({bulletsSupported}), pickups={pickups.Length} ({pickupsSupported}).";
            }
            updates.Writer.TryWrite(JsonSerializer.Serialize(packet));
            if (status != lastStatus && DateTime.UtcNow >= nextReport)
            {
                Monitor.Log(status, LogLevel.Info);
                lastStatus = status;
                nextReport = DateTime.UtcNow.AddSeconds(1);
            }
        }
        catch (Exception error)
        {
            string detail = error.GetType().Name + ": " + error.Message;
            if (detail.Length > 300) detail = detail[..300];
            updates.Writer.TryWrite(JsonSerializer.Serialize(new { protocol = 3, instance,
                sequence = ++sequence, pid = Environment.ProcessId, stamp = started,
                frequency = Stopwatch.Frequency, active = false, read_only = true, error = detail }));
            if (DateTime.UtcNow >= nextReport)
            {
                Monitor.Log("Read-only state unavailable: " + error.Message, LogLevel.Warn);
                nextReport = DateTime.UtcNow.AddSeconds(2);
            }
        }
    }

    private async Task Serve()
    {
        while (!stop.IsCancellationRequested)
        {
            try
            {
                using var pipe = new NamedPipeServerStream(PipeName, PipeDirection.Out, 1,
                    PipeTransmissionMode.Byte, PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
                await pipe.WaitForConnectionAsync(stop.Token);
                using var writer = new StreamWriter(pipe, new UTF8Encoding(false), 16384, true) { AutoFlush = true };
                while (pipe.IsConnected && !stop.IsCancellationRequested)
                {
                    // Wake on a game tick instead of a short Windows timer.
                    // A stalled consumer retains only the newest state.
                    string value = await updates.Reader.ReadAsync(stop.Token);
                    while (updates.Reader.TryRead(out string? newer)) value = newer;
                    await writer.WriteLineAsync(value).WaitAsync(stop.Token);
                }
            }
            catch (OperationCanceledException) { break; }
            catch (IOException) { await Task.Delay(250, stop.Token); }
            catch (UnauthorizedAccessException) { await Task.Delay(1000, stop.Token); }
        }
    }
}

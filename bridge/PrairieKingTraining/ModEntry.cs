using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HarmonyLib;
using Microsoft.Xna.Framework;
using PrairieKingNative;
using StardewModdingAPI;
using StardewModdingAPI.Events;
using StardewValley;
using StardewValley.Minigames;

namespace PrairieKingTraining;

// Separate from the read-only play bridge. Disabled until an explicit console
// command in a disposable PKTraining profile. Never emits OS keyboard input.
public sealed class ModEntry : Mod
{
    private const int RequestsPerUpdate = 256;
    private const double RequestBudgetMs = 40;
    private const int PreviewFramesPerSecond = 2;
    private const int FinalWave = 12;

    internal static ModEntry? Current;
    internal bool Enabled, Stepping;
    private AbigailGame? game;
    private IMinigame? previousGame;
    private Random? previousRandom;
    private Random? trainingRandom;
    private bool? previousPauseWhenUnfocused;
    private Game? trainingLoop;
    private bool previousFixedTimeStep;
    private TimeSpan previousInactiveSleepTime;
    private long nextPreviewFrame;
    private CancellationTokenSource? stop;
    private TcpListener? listener;
    private BlockingCollection<Job>? jobs;
    private readonly string instance = Guid.NewGuid().ToString("N");
    private long ticks, sequence;
    private int highestWave;
    private bool episodeEnded;
    private bool beforeFinalBossDefeat;
    private AbigailGame.GameKeys[] actionButtons = Array.Empty<AbigailGame.GameKeys>();
    private int inputTicks, moveTicks, aimTicks, movedTicks, shotsObserved;
    private object? inputReceipt;
    private readonly Dictionary<int, long> births = new();
    private readonly HashSet<int> killed = new(), picked = new();
    private readonly Dictionary<string, double> events = new();
    private sealed record UseState(AbigailGame.CowboyMonster[]? Victims, bool Manual);
    private static readonly (int x, int y)[] Directions = { (0,0),(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,-1),(-1,1),(1,1) };
    private sealed record Job(JsonElement Request, TaskCompletionSource<object> Result);

    public override void Entry(IModHelper helper)
    {
        Current = this;
        var harmony = new Harmony(ModManifest.UniqueID);
        Patch(typeof(AbigailGame), "tick", nameof(AllowTick));
        // Inject only at this minigame's logical input boundary. SMAPI also
        // patches InputState; replacing the global keyboard getter is not a
        // reliable receipt that AbigailGame actually consumed an action.
        Patch(typeof(AbigailGame), "_UpdateInput", nameof(Buttons));
        Patch(typeof(AbigailGame), "SaveGame", nameof(AllowSave));
        Patch(typeof(AbigailGame), "LoadGame", nameof(AllowLoad));
        Patch(typeof(Stats), "checkForMiniGameAchievements", nameof(AllowSave));
        Patch(typeof(AbigailGame), "playerDie", nameof(BeforeDeath), nameof(AfterDeath));
        Patch(typeof(AbigailGame), "getPowerUp", null, nameof(Pickup));
        Patch(typeof(AbigailGame.CowboyMonster), "takeDamage", nameof(BeforeDamage), nameof(AfterDamage));
        Patch(typeof(AbigailGame.Outlaw), "takeDamage", nameof(BeforeDamage), nameof(AfterDamage));
        Patch(typeof(AbigailGame.Dracula), "takeDamage", nameof(BeforeFinalDamage), nameof(AfterDamage));
        var monsterConstructor = AccessTools.Constructor(typeof(AbigailGame.CowboyMonster), new[] { typeof(int), typeof(Point) });
        if (monsterConstructor == null) throw new MissingMethodException("Original monster constructor changed.");
        harmony.Patch(monsterConstructor, postfix: new HarmonyMethod(typeof(ModEntry), nameof(Spawned)));
        Patch(typeof(AbigailGame), "usePowerup", nameof(BeforeUse), nameof(AfterUse));
        helper.Events.GameLoop.UpdateTicking += OnTick;
        helper.Events.GameLoop.ReturnedToTitle += (_, _) => Stop();
        helper.ConsoleCommands.Add("pk_train_start", "Start original-game training on loopback; PKTraining profile only.", Start);
        helper.ConsoleCommands.Add("pk_train_stop", "Stop training and restore the previous minigame.", (_, _) => Stop());
        Monitor.Log("Original training adapter loaded but DISABLED. No game is started automatically.", LogLevel.Info);

        void Patch(Type type, string method, string? prefix, string? postfix = null)
        {
            var target = (method == "takeDamage" ? AccessTools.DeclaredMethod(type, method, new[] { typeof(int) })
                : AccessTools.Method(type, method)) ?? throw new MissingMethodException(type.FullName, method);
            harmony.Patch(target, prefix == null ? null : new HarmonyMethod(typeof(ModEntry), prefix),
                postfix == null ? null : new HarmonyMethod(typeof(ModEntry), postfix));
        }
    }

    private void Start(string command, string[] args)
    {
        if (Enabled) { Monitor.Log("Training already enabled.", LogLevel.Warn); return; }
        if (!Context.IsWorldReady || Context.IsMultiplayer || Game1.player.Name != "PKTraining" || Game1.currentMinigame != null)
        { Monitor.Log("Load a disposable SINGLE-PLAYER character named PKTraining, and leave any minigame first. No game state changed.", LogLevel.Error); return; }
        int port = args.Length == 1 && int.TryParse(args[0], out int requested) ? requested : 17400;
        if (port < 1024 || port > 65535) { Monitor.Log("Invalid port.", LogLevel.Error); return; }
        try
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start(1);
            previousGame = Game1.currentMinigame;
            previousRandom = Game1.random;
            previousPauseWhenUnfocused = Game1.options.pauseWhenOutOfFocus;
            Game1.options.pauseWhenOutOfFocus = false;
            var loop = GameRunner.instance;
            previousFixedTimeStep = loop.IsFixedTimeStep;
            previousInactiveSleepTime = loop.InactiveSleepTime;
            trainingLoop = loop;
            loop.IsFixedTimeStep = false;
            loop.InactiveSleepTime = TimeSpan.Zero;
            nextPreviewFrame = 0;
            stop = new CancellationTokenSource();
            Enabled = true;
            Reset(42);
            var queue = new BlockingCollection<Job>(1);
            jobs = queue;
            var token = stop.Token;
            var server = listener;
            _ = Task.Run(() => Serve(server, queue, token));
            Monitor.Log($"Original training READY on 127.0.0.1:{port}. Game waits for step requests. pk_train_stop exits.", LogLevel.Info);
        }
        catch (Exception error) { Stop(); Monitor.Log(error.ToString(), LogLevel.Error); }
    }

    private void Stop()
    {
        Enabled = Stepping = false;
        if (trainingLoop is { } loop)
        {
            loop.IsFixedTimeStep = previousFixedTimeStep;
            loop.InactiveSleepTime = previousInactiveSleepTime;
            trainingLoop = null;
        }
        stop?.Cancel(); listener?.Stop(); listener = null;
        stop = null;
        if (game != null && ReferenceEquals(Game1.currentMinigame, game)) Game1.currentMinigame = previousGame;
        if (previousRandom != null) Game1.random = previousRandom;
        if (previousPauseWhenUnfocused.HasValue) Game1.options.pauseWhenOutOfFocus = previousPauseWhenUnfocused.Value;
        previousPauseWhenUnfocused = null;
        previousRandom = null; game = null; actionButtons = Array.Empty<AbigailGame.GameKeys>();
        if (jobs is { } queue)
        {
            jobs = null;
            queue.CompleteAdding();
            while (queue.TryTake(out var job)) job.Result.TrySetException(new IOException("Training stopped."));
        }
    }

    private void Reset(int seed)
    {
        var otherRandom = Game1.random;
        trainingRandom = new Random(seed);
        try
        {
            Game1.random = trainingRandom;
            game = new AbigailGame(null);
            AbigailGame.onStartMenu = false;
            Game1.currentMinigame = game;
        }
        finally { Game1.random = otherRandom; }
        ticks = 0; episodeEnded = beforeFinalBossDefeat = false; actionButtons = Array.Empty<AbigailGame.GameKeys>();
        highestWave = Math.Clamp(AbigailGame.whichWave, 0, FinalWave);
        inputReceipt = null; births.Clear(); killed.Clear(); picked.Clear();
        ClearEvents();
    }

    private void ClearEvents()
    {
        events.Clear(); picked.Clear();
        foreach (string key in new[] { "life_lost", "kills", "damage_dealt", "stage_cleared", "coin_value", "items_picked", "items_used",
            "missed_coin_value", "missed_items", "kill_latency_sum", "seconds", "victory", "game_over", "pre_final_boss" }) events[key] = 0;
    }

    private void OnTick(object? sender, UpdateTickingEventArgs e)
    {
        if (!Enabled) return;
        if (!Context.IsWorldReady || Context.IsMultiplayer || Game1.player.Name != "PKTraining") { Stop(); return; }
        if (jobs is not { } queue || trainingLoop is not { } loop) return;
        long now = Stopwatch.GetTimestamp();
        // Limit actual presents, since a draw can otherwise wait for vblank
        // even when the update clock is no longer fixed.
        if (now < nextPreviewFrame) loop.SuppressDraw();
        else nextPreviewFrame = now + Stopwatch.Frequency / PreviewFramesPerSecond;

        // Keep servicing serial RPCs while the client receives and sends the
        // next action, then yield to the host update and window event loop.
        var budget = Stopwatch.StartNew();
        for (int i = 0; i < RequestsPerUpdate; i++)
        {
            double remaining = RequestBudgetMs - budget.Elapsed.TotalMilliseconds;
            if (remaining <= 0 || !queue.TryTake(out var job, (int)remaining)) break;
            if (!job.Result.Task.IsCompleted) Process(job);
        }
    }

    private void Process(Job job)
    {
        try
        {
            string? op = job.Request.GetProperty("op").GetString();
            if (op == "reset") Reset(job.Request.GetProperty("seed").GetInt32());
            else if (op == "step") Advance(job.Request);
            else throw new InvalidOperationException("Unsupported training operation.");
            job.Result.TrySetResult(new { protocol = 1, origin = "stardew-original", instance, sequence = ++sequence,
                state = NativeSnapshot.Capture(game!, ticks, includeGuidance: true), events = new Dictionary<string, double>(events), input = inputReceipt,
                terminated = episodeEnded || AbigailGame.gameOver || AbigailGame.endCutscene || game!.quit,
                terminal_reason = AbigailGame.gameOver || game!.quit ? "game_over"
                    : beforeFinalBossDefeat ? "before_final_boss_defeat"
                    : AbigailGame.endCutscene ? "victory" : null });
        }
        catch (Exception error) { Stepping = false; actionButtons = Array.Empty<AbigailGame.GameKeys>(); job.Result.TrySetException(error); }
    }

    private void Advance(JsonElement request)
    {
        if (game == null || episodeEnded || AbigailGame.gameOver || AbigailGame.endCutscene || game.quit) throw new InvalidOperationException("Reset is required.");
        int[] action = request.GetProperty("action").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int repeat = request.GetProperty("ticks").GetInt32();
        if (action.Length != 3 || action[0] < 0 || action[0] > 8 || action[1] < 0 || action[1] > 8
            || action[2] < 0 || action[2] > 1 || repeat < 1 || repeat > 8) throw new InvalidOperationException("Invalid finite action.");
        var keys = new List<AbigailGame.GameKeys>();
        var move = Directions[action[0]]; var aim = Directions[action[1]];
        if (move.x < 0) keys.Add(AbigailGame.GameKeys.MoveLeft); if (move.x > 0) keys.Add(AbigailGame.GameKeys.MoveRight);
        if (move.y < 0) keys.Add(AbigailGame.GameKeys.MoveUp); if (move.y > 0) keys.Add(AbigailGame.GameKeys.MoveDown);
        if (aim.x < 0) keys.Add(AbigailGame.GameKeys.ShootLeft); if (aim.x > 0) keys.Add(AbigailGame.GameKeys.ShootRight);
        if (aim.y < 0) keys.Add(AbigailGame.GameKeys.ShootUp); if (aim.y > 0) keys.Add(AbigailGame.GameKeys.ShootDown);
        if (action[2] == 1 && game.heldItem != null) keys.Add(AbigailGame.GameKeys.UsePowerup);
        actionButtons = keys.ToArray(); ClearEvents();
        inputTicks = moveTicks = aimTicks = movedTicks = shotsObserved = 0;
        var before = game.playerPosition;
        bool expectInput = AbigailGame.startTimer <= 0;
        var otherRandom = Game1.random;
        try
        {
            Game1.random = trainingRandom!;
            Stepping = true;
            for (int i = 0; i < repeat; i++)
            {
                foreach (var monster in AbigailGame.monsters) births.TryAdd(RuntimeHelpers.GetHashCode(monster), ticks);
                var prior = AbigailGame.powerups.ToArray();
                var priorBullets = game.bullets.Select(RuntimeHelpers.GetHashCode).ToHashSet();
                var position = game.playerPosition;
                bool canMove = AbigailGame.deathTimer <= 0 && !AbigailGame.scrollingMap
                    && !AbigailGame.gopherTrain && AbigailGame.holdItemTimer <= 0;
                int deaths = (int)events["life_lost"], world = AbigailGame.world, wave = AbigailGame.whichWave;
                bool ended = game.tick(new GameTime(TimeSpan.FromTicks(ticks * 166667), TimeSpan.FromTicks(166667)));
                int reachedWave = Math.Min(AbigailGame.whichWave, FinalWave);
                if (reachedWave > highestWave)
                {
                    events["stage_cleared"] += reachedWave - highestWave;
                    highestWave = reachedWave;
                }
                if (AbigailGame.playerMovementDirections.Count > 0) moveTicks++;
                if (AbigailGame.playerShootingDirections.Count > 0) aimTicks++;
                if (canMove && events["life_lost"] == deaths && !AbigailGame.scrollingMap
                    && position != game.playerPosition) movedTicks++;
                shotsObserved += game.bullets.Count(b => !priorBullets.Contains(RuntimeHelpers.GetHashCode(b)));
                ticks++; events["seconds"] += 1.0 / 60;
                bool cleanup = deaths != (int)events["life_lost"] || world != AbigailGame.world
                    || wave != AbigailGame.whichWave || AbigailGame.scrollingMap;
                foreach (var item in prior)
                    if ((item.duration <= 0 || cleanup) && !AbigailGame.powerups.Contains(item)
                        && !picked.Contains(RuntimeHelpers.GetHashCode(item)))
                    {
                        if (item.which == AbigailGame.coin1) events["missed_coin_value"]++;
                        else if (item.which == AbigailGame.coin5) events["missed_coin_value"] += 5;
                        else if (item.which >= 0 && item.which <= 10) events["missed_items"]++;
                    }
                if (ended || beforeFinalBossDefeat || AbigailGame.gameOver || AbigailGame.endCutscene || game.quit)
                { episodeEnded = true; break; }
            }
            events["victory"] = AbigailGame.endCutscene ? 1 : 0;
            events["game_over"] = AbigailGame.gameOver || game.quit ? 1 : 0;
            events["pre_final_boss"] = beforeFinalBossDefeat && events["game_over"] == 0 ? 1 : 0;
            var after = game.playerPosition;
            inputReceipt = new { action, input_ticks = inputTicks, move_ticks = moveTicks, aim_ticks = aimTicks,
                moved_ticks = movedTicks, shots_observed = shotsObserved,
                before = new[] { before.X, before.Y }, after = new[] { after.X, after.Y } };
            if (inputTicks == 0 && expectInput)
                throw new InvalidOperationException("Original minigame did not consume its logical input. Training stopped.");
        }
        finally { Stepping = false; actionButtons = Array.Empty<AbigailGame.GameKeys>(); Game1.random = otherRandom; }
    }

    private object Describe()
    {
        var assembly = typeof(AbigailGame).Assembly;
        using var stream = File.OpenRead(assembly.Location);
        using var checksum = SHA256.Create();
        return new { protocol = 1, origin = "stardew-original", instance,
            pid = Environment.ProcessId, adapter_version = ModManifest.Version.ToString(), input_mode = "native-buttons-v1",
            guidance = "rule-policy-v1", stop_rule = "before-final-boss-defeat-v1", event_schema = "native-events-v2",
            game_version = assembly.GetName().Version?.ToString(),
            game_sha256 = Convert.ToHexString(checksum.ComputeHash(stream)).ToLowerInvariant() };
    }

    private async Task Serve(TcpListener server, BlockingCollection<Job> queue, CancellationToken cancellation)
    {
        object? hello = null;
        while (!cancellation.IsCancellationRequested)
        {
            try
            {
                using var client = await server.AcceptTcpClientAsync(cancellation);
                client.NoDelay = true;
                using var stream = client.GetStream();
                while (!cancellation.IsCancellationRequested)
                {
                    byte[] header = await Read(stream, 4, cancellation);
                    int length = BitConverter.ToInt32(header, 0);
                    if (length < 2 || length > 8192) throw new IOException("Request size exceeds limit.");
                    using var json = JsonDocument.Parse(await Read(stream, length, cancellation));
                    object response;
                    if (json.RootElement.GetProperty("op").GetString() == "hello")
                    {
                        response = hello ??= Describe();
                    }
                    else
                    {
                        var result = new TaskCompletionSource<object>(TaskCreationOptions.RunContinuationsAsynchronously);
                        if (!queue.TryAdd(new Job(json.RootElement.Clone(), result)))
                            throw new IOException("A training request is already pending.");
                        try { response = await result.Task.WaitAsync(TimeSpan.FromSeconds(30), cancellation); }
                        catch (Exception error) { result.TrySetCanceled(); response = new { error = error.Message }; }
                    }
                    byte[] body = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(response));
                    await stream.WriteAsync(BitConverter.GetBytes(body.Length), cancellation);
                    await stream.WriteAsync(body, cancellation);
                }
            }
            catch (OperationCanceledException) { break; }
            catch (Exception error) { if (!cancellation.IsCancellationRequested) Monitor.Log("Training client disconnected: " + error.Message, LogLevel.Trace); }
        }
    }

    private static async Task<byte[]> Read(NetworkStream stream, int length, CancellationToken cancellation)
    {
        var bytes = new byte[length]; int offset = 0;
        while (offset < length)
        {
            int read = await stream.ReadAsync(bytes.AsMemory(offset), cancellation);
            if (read == 0) throw new IOException("Training connection closed.");
            offset += read;
        }
        return bytes;
    }

    private void RecordKill(AbigailGame.CowboyMonster monster)
    {
        int id = RuntimeHelpers.GetHashCode(monster);
        if (!killed.Add(id)) return;
        if (killed.Count > 16384) throw new InvalidOperationException("Episode event bound exceeded.");
        events["kills"]++;
        events["kill_latency_sum"] += births.TryGetValue(id, out long born) ? (ticks - born) / 60.0 : 0;
        births.Remove(id);
    }

    private static bool AllowTick(AbigailGame __instance, ref bool __result)
    {
        if (Current is { Enabled: true } c && ReferenceEquals(c.game, __instance) && !c.Stepping)
        { __result = false; return false; }
        return true;
    }
    private static bool Buttons(AbigailGame __instance, HashSet<AbigailGame.GameKeys> ____buttonHeldState)
    {
        if (Current is not { Enabled: true, Stepping: true } c || !ReferenceEquals(c.game, __instance)) return true;
        ____buttonHeldState.Clear();
        foreach (var key in c.actionButtons) ____buttonHeldState.Add(key);
        c.inputTicks++;
        // Original tick updates held-frame counters, calls _ProcessInputs, and
        // performs all movement, shooting, collisions and item effects itself.
        return false;
    }
    private static bool AllowSave() => Current?.Enabled != true;
    private static bool AllowLoad(ref bool __result)
    { if (Current?.Enabled == true) { __result = false; return false; } return true; }
    private static void BeforeDeath(AbigailGame __instance, out int __state) => __state = __instance.lives;
    private static void AfterDeath(AbigailGame __instance, int __state)
    { if (Current is { Enabled: true, Stepping: true } c && __instance.lives < __state) c.events["life_lost"] += __state - __instance.lives; }
    private static void Pickup(AbigailGame.CowboyPowerup __0, bool __result)
    {
        if (Current is not { Enabled: true, Stepping: true } c || !__result) return;
        c.picked.Add(RuntimeHelpers.GetHashCode(__0));
        if (__0.which == AbigailGame.coin1) c.events["coin_value"]++;
        else if (__0.which == AbigailGame.coin5) c.events["coin_value"] += 5;
        else if (__0.which >= 0 && __0.which <= 10) c.events["items_picked"]++;
    }
    private static void BeforeDamage(AbigailGame.CowboyMonster __instance, out int __state) => __state = __instance.health;
    private static void AfterDamage(AbigailGame.CowboyMonster __instance, int __state, bool __result, MethodBase __originalMethod)
    {
        if (Current is not { Enabled: true, Stepping: true } c) return;
        c.events["damage_dealt"] += Math.Max(0, __state - Math.Max(0, __instance.health));
        if (__result && __instance.health <= 0 && __originalMethod.DeclaringType == typeof(AbigailGame.CowboyMonster))
            c.RecordKill(__instance);
    }
    private static bool BeforeFinalDamage(AbigailGame.Dracula __instance, int __0, int ___phase, ref bool __result, out int __state)
    {
        __state = __instance.health;
        // Verified original 1.6.15 Dracula logic: phase -1 ignores damage;
        // native defeat is below zero. Stop conservatively at the zero boundary
        // as well, leaving the original boss alive with positive health.
        if (Current is { Enabled: true, Stepping: true } c && ___phase != -1
            && __0 > 0 && __instance.health >= 0 && __0 >= __instance.health)
        {
            c.beforeFinalBossDefeat = true;
            __result = false; // Do not call the native lethal hit or remove this boss.
            return false;
        }
        return true;
    }
    private static void Spawned(AbigailGame.CowboyMonster __instance)
    { if (Current is { Enabled: true, Stepping: true } c) c.births[RuntimeHelpers.GetHashCode(__instance)] = c.ticks; }
    private static bool BeforeUse(int __0, out UseState __state)
    {
        var c = Current;
        bool active = c is { Enabled: true, Stepping: true };
        __state = new UseState(active && __0 == AbigailGame.POWERUP_NUKE ? AbigailGame.monsters.ToArray() : null,
            active && c!.actionButtons.Contains(AbigailGame.GameKeys.UsePowerup) && c.game!.heldItem?.which == __0);
        // Native nukes clear the whole list outside shootout rooms, bypassing
        // takeDamage. Guard that path too; shootout nukes use takeDamage(30).
        if (active && __0 == AbigailGame.POWERUP_NUKE && !AbigailGame.shootoutLevel
            && AbigailGame.monsters.Any(m => m is AbigailGame.Dracula))
        {
            c!.beforeFinalBossDefeat = true;
            __state = new UseState(null, false);
            return false;
        }
        return true;
    }
    private static void AfterUse(int __0, UseState __state)
    {
        if (Current is not { Enabled: true, Stepping: true } c) return;
        if (__state.Manual) c.events["items_used"]++;
        if (__state.Victims != null) foreach (var monster in __state.Victims) if (!AbigailGame.monsters.Contains(monster)) c.RecordKill(monster);
    }
}

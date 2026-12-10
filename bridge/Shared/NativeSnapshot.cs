using System.Runtime.CompilerServices;
using StardewValley.Minigames;

namespace PrairieKingNative;

// Original engine fields only. This file implements no physics or enemy rules.
public static class NativeSnapshot
{
    public static object Capture(AbigailGame game, long ticks, bool includeGuidance = false)
    {
        int tile = (int)AbigailGame.TileSize;
        if (AbigailGame.map == null || AbigailGame.map.GetLength(0) != 16 || AbigailGame.map.GetLength(1) != 16)
            throw new InvalidOperationException("Unsupported original map dimensions.");
        if (AbigailGame.monsters.Count > 512 || game.bullets.Count > 512
            || AbigailGame.enemyBullets.Count > 512 || AbigailGame.powerups.Count > 512)
            throw new InvalidOperationException("Original entity count exceeds supported bounds.");
        var p = game.playerBoundingBox;
        var tiles = new int[256];
        for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) tiles[y * 16 + x] = AbigailGame.map[x, y];
        string phase = game.quit ? "game_over" : AbigailGame.gameOver ? "game_over"
            : AbigailGame.endCutscene ? "victory" : AbigailGame.onStartMenu ? "menu"
            : AbigailGame.deathTimer > 0 ? "respawn"
            : AbigailGame.scrollingMap || AbigailGame.gopherTrain || game.motionPause > 0 || AbigailGame.holdItemTimer > 0 ? "transition"
            : AbigailGame.shopping ? "shop" : AbigailGame.waitingForPlayerToMoveDownAMap ? "exit" : "battle";
        double[] scalars = { game.lives, game.coins, AbigailGame.world, AbigailGame.whichWave,
            AbigailGame.waveTimer, game.shotTimer, game.shootingDelay, game.bulletDamage,
            game.runSpeedLevel, game.fireSpeedLevel, AbigailGame.playerInvincibleTimer, AbigailGame.deathTimer,
            ticks * 1000.0 / 60, AbigailGame.monsters.Count, AbigailGame.enemyBullets.Count,
            game.bullets.Count, AbigailGame.powerups.Count, AbigailGame.shopping ? 1 : 0,
            AbigailGame.waitingForPlayerToMoveDownAMap ? 1 : 0, AbigailGame.scrollingMap ? 1 : 0,
            AbigailGame.zombieModeTimer > 0 ? 1 : 0, game.heldItem != null ? 1 : 0,
            AbigailGame.holdItemTimer > 0 ? 1 : 0, AbigailGame.gameOver ? 1 : 0,
            AbigailGame.endCutscene ? 1 : 0, AbigailGame.onStartMenu ? 1 : 0,
            AbigailGame.gopherTrain ? 1 : 0, game.quit ? 1 : 0 };
        var effects = new int[11];
        foreach (var item in game.activePowerups) if (item.Key >= 0 && item.Key < 11) effects[item.Key] = Math.Max(0, item.Value);
        return new { schema = 1, origin = "stardew-original", game_version = typeof(AbigailGame).Assembly.GetName().Version?.ToString(),
            phase, width = 16 * tile, height = 16 * tile,
            guidance = includeGuidance ? RuleSnapshot.Capture(game) : null,
            player = new[] { p.X, p.Y, p.Width, p.Height }, scalars, tiles,
            held_item = game.heldItem?.which ?? -1, effects,
            enemies = AbigailGame.monsters.Select(e => new { id = RuntimeHelpers.GetHashCode(e),
                x = e.position.Center.X, y = e.position.Center.Y, width = e.position.Width, height = e.position.Height,
                kind = e.type, health = Math.Max(0, e.health) }).ToArray(),
            own_bullets = game.bullets.Select(e => new { id = RuntimeHelpers.GetHashCode(e),
                x = e.position.X, y = e.position.Y, dx = e.motion.X, dy = e.motion.Y }).ToArray(),
            enemy_bullets = AbigailGame.enemyBullets.Select(e => new { id = RuntimeHelpers.GetHashCode(e),
                x = e.position.X, y = e.position.Y, dx = e.motion.X, dy = e.motion.Y }).ToArray(),
            pickups = AbigailGame.powerups.Select(e => new { id = RuntimeHelpers.GetHashCode(e),
                x = e.position.X + tile / 2, y = e.position.Y + tile / 2, kind = e.which,
                remaining_ms = e.duration, value = e.which == AbigailGame.coin1 ? 1 : e.which == AbigailGame.coin5 ? 5 : 0 }).ToArray(),
            store = game.storeItems.Take(8).Select(e => new { id = e.Value,
                x = e.Key.Center.X, y = e.Key.Center.Y, kind = e.Value, price = game.getPriceForItem(e.Value) }).ToArray() };
    }
}

using StardewValley.Minigames;

namespace PrairieKingNative;

// Read-only profiles shared by desktop rules and real-game demonstrations.
// No calls to tick, spawnBullets, reset, or any input/state mutation.
public static class RuleSnapshot
{
    public sealed record View(string phase, object? exit, List<int> blocked,
        List<int> shot_blocked, object combat, List<object> transit_obstacles);

    public static View Capture(AbigailGame game)
    {
        float x = game.playerPosition.X, y = game.playerPosition.Y;
        int tile = (int)AbigailGame.TileSize;
        var blocked = new List<int>();
        var shotBlocked = new List<int>();
        bool mapSupported = AbigailGame.map != null
            && AbigailGame.map.GetLength(0) == AbigailGame.mapWidth
            && AbigailGame.map.GetLength(1) == AbigailGame.mapHeight;
        if (mapSupported)
            for (int row = 0; row < AbigailGame.mapHeight; row++)
                for (int col = 0; col < AbigailGame.mapWidth; col++)
                {
                    if (!AbigailGame.isMapTilePassable(AbigailGame.map![col, row]))
                        blocked.Add(row * AbigailGame.mapWidth + col);
                    // updateBullets tests tile 7, independently of player passability.
                    if (AbigailGame.map![col, row] == 7)
                        shotBlocked.Add(row * AbigailGame.mapWidth + col);
                }
        // Verified against spawnBullets/tick in the supported game assembly.
        // Never call spawnBullets or mutate any game field to obtain this profile.
        double movementScale = Math.Pow(1.25, game.runSpeedLevel)
            * (game.activePowerups.ContainsKey(6) ? 1.5 : 1)
            * (AbigailGame.zombieModeTimer > 0 ? 1.5 : 1);
        int interval = game.shootingDelay;
        if (game.activePowerups.ContainsKey(3)) interval /= 4;
        for (int i = 0; i < game.fireSpeedLevel; i++) interval = interval * 3 / 4;
        if (game.activePowerups.ContainsKey(7)) interval = interval * 3 / 2;
        var shotPatterns = new List<object>();
        var raySets = new List<List<object>>();
        foreach (var direction in new[] { (0,-1), (1,-1), (1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1) })
        {
            int dx = direction.Item1, dy = direction.Item2;
            bool diagonal = dx != 0 && dy != 0;
            int ox = 24, oy = 18;
            if (diagonal) { ox += dx * tile / 2; oy += dy < 0 ? -tile / 2 : tile / 4; }
            else if (dy < 0) oy -= 22;
            else if (dy > 0) oy += 10;
            else { ox += dx * 16; oy -= 6; }
            int vx = dx * (diagonal ? 5 : 8), vy = dy * (diagonal ? 5 : 8);
            var rays = new List<object> { new { ox, oy, vx = vx * 60, vy = vy * 60 } };
            if (game.activePowerups.ContainsKey(7) || game.spreadPistol)
                foreach (int spread in new[] { -2, 2 })
                {
                    int sx = vx, sy = vy;
                    if (diagonal) { sx -= dx * dy * spread; sy += spread; }
                    else if (dx == 0) sx = spread;
                    else sy = spread;
                    rays.Add(new { ox, oy, vx = sx * 60, vy = sy * 60 });
                }
            shotPatterns.Add(new { dx, dy, rays });
            raySets.Add(rays);
        }
        if (game.activePowerups.ContainsKey(2))
        {
            var allRays = raySets.SelectMany(rays => rays).ToArray();
            shotPatterns.Clear();
            foreach (var direction in new[] { (0,-1), (1,-1), (1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1) })
                shotPatterns.Add(new { dx = direction.Item1, dy = direction.Item2, rays = allRays });
        }
        bool arrow = AbigailGame.waitingForPlayerToMoveDownAMap
            && (!AbigailGame.shopping || AbigailGame.merchantShopOpen || AbigailGame.merchantLeaving);
        var reward = AbigailGame.powerups.Where(item => item.which == AbigailGame.POWERUP_LOG
            || item.which == AbigailGame.POWERUP_SKULL || item.which == AbigailGame.POWERUP_HEART)
            .OrderBy(item => Math.Abs(item.position.X - x) + Math.Abs(item.position.Y - y)).FirstOrDefault();
        string phase = game.quit ? "exited" : AbigailGame.gameOver ? "game_over"
            : AbigailGame.endCutscene ? "victory" : AbigailGame.onStartMenu || game.gamerestartTimer > 0 ? "menu"
            : AbigailGame.deathTimer > 0 ? "respawn"
            : AbigailGame.scrollingMap || AbigailGame.gopherTrain || game.motionPause > 0 || AbigailGame.holdItemTimer > 0 ? "transition"
            : arrow ? "exit" : AbigailGame.waitingForPlayerToMoveDownAMap ? "transition"
            : AbigailGame.monsters.Count == 0 && reward != null ? "reward" : "battle";
        object? exit = phase == "exit"
            ? new { x = AbigailGame.mapWidth * tile / 2.0, y = AbigailGame.mapHeight * tile - tile / 2.0, dx = 0, dy = 1 }
            : phase == "reward" && reward != null
            ? new { x = reward.position.X + tile / 2.0, y = reward.position.Y + tile / 2.0, dx = 0, dy = 0 } : null;
        var transitObstacles = new List<object>();
        if (AbigailGame.shopping)
        {
            foreach (var rect in game.storeItems.Keys.Take(32))
                transitObstacles.Add(new { x = rect.X, y = rect.Y, width = rect.Width, height = rect.Height });
            var merchant = game.merchantBox;
            if (merchant.Width > 0 && merchant.Height > 0)
                transitObstacles.Add(new { x = merchant.X, y = merchant.Y, width = merchant.Width, height = merchant.Height });
        }
        return new View(phase, exit, blocked, shotBlocked,
            new { sprite_x = x, sprite_y = y, shot_wait_ms = Math.Max(0, game.shotTimer),
                shot_interval_ms = Math.Max(20, interval), damage = game.bulletDamage,
                move_speed = 3 * movementScale * 60, diagonal_speed = 2 * movementScale * 60,
                patterns = shotPatterns }, transitObstacles);
    }
}

"""Bounded, eight-direction prediction using the bridge's verified shot profile."""

from dataclasses import dataclass
import math

from .state import Direction, RuleParams


def overlap_time(x, y, vx, vy, box, size=0, limit=2.0):
    """First 60 Hz collision of a moving top-left point with an expanded box."""
    enter, leave = 0.0, limit
    for position, velocity, low, high in ((x, vx, box.x - size, box.x + box.width),
                                          (y, vy, box.y - size, box.y + box.height)):
        if abs(velocity) < 1e-9:
            if not low < position < high:
                return None
        else:
            a, b = (low - position) / velocity, (high - position) / velocity
            enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
            if enter > leave:
                return None
    moment = max(1, math.floor(enter * 60 + 1e-8) + 1) / 60
    return moment if moment < leave and moment <= limit else None


@dataclass(frozen=True)
class Shot:
    target: object
    direction: Direction
    hit: bool
    miss: float
    travel: float
    utility: float


def alignment_error(state, shot, shift, age):
    """Cheap movement score from the actual muzzle, without a second target search."""
    profile, target = state.combat, shot.target
    lead = max(age, profile.shot_wait)
    ax, ay = target.aim_velocity or (target.vx, target.vy)
    tx = target.box.center[0] + ax * lead
    ty = target.box.center[1] + ay * lead
    rays = next(rays for direction, rays in profile.shot_patterns if direction is shot.direction)
    best = float("inf")
    for ox, oy, vx, vy in rays:
        x, y = profile.sprite_x + shift[0] + ox + 6, profile.sprite_y + shift[1] + oy + 6
        rx, ry = vx - ax, vy - ay
        flight = max(0, min(1.0, ((tx - x) * rx + (ty - y) * ry) / max(1, rx * rx + ry * ry)))
        best = min(best, math.hypot(x + rx * flight - tx, y + ry * flight - ty))
    return best


def solutions(state, age=0.0, shift=(0.0, 0.0), preferred=None, *,
              close_threat_weight=RuleParams.close_threat_weight, closing_speed_weight=RuleParams.closing_speed_weight):
    profile = state.combat
    if profile is None or not state.enemies:
        return ()
    # Bound work in crowded waves, retaining the previous target if still alive.
    px, py = state.player.box.center
    targets = sorted(state.enemies, key=lambda t: math.dist((px, py), t.box.center))[:16]
    kept = next((t for t in state.enemies if t.identifier == preferred), None)
    if kept is not None and kept not in targets:
        targets[-1] = kept
    delay = max(0.0, profile.shot_wait - age)
    lead = age + delay
    ray_cache = {}
    for direction, rays in profile.shot_patterns:
        for ray in rays:
            if ray in ray_cache:
                continue
            ox, oy, vx, vy = ray
            x, y = profile.sprite_x + shift[0] + ox, profile.sprite_y + shift[1] + oy
            wall = min((t for obstacle in state.shot_obstacles
                        if (t := overlap_time(x, y, vx, vy, obstacle)) is not None), default=2.01)
            for position, velocity, extent in ((x, vx, state.width), (y, vy, state.height)):
                if velocity:
                    boundary = (extent - position) / velocity if velocity > 0 else -position / velocity
                    wall = min(wall, max(0.0, boundary))
            ray_cache[ray] = direction, x, y, vx, vy, wall
    # A spread pattern can share rays with other buttons. Count each target
    # once per physical ray, never across different rays of the same pattern.
    hits = dict.fromkeys(ray_cache, 0)
    candidates = []
    for target in targets:
        dx, dy = target.box.center[0] - px, target.box.center[1] - py
        dist = math.hypot(dx, dy)
        closing = max(0.0, -(dx * target.vx + dy * target.vy) / max(1.0, dist))
        urgency = min(65.0, max(0.0, 280.0 - dist) * close_threat_weight
                      + min(closing, 240.0) * closing_speed_weight)
        hits_needed = math.ceil(max(1, target.health or 1) / profile.damage)
        ax, ay = target.aim_velocity or (target.vx, target.vy)
        tx, ty = target.box.x + ax * lead, target.box.y + ay * lead
        # Keep a constant-velocity prediction bounded to the current field.
        tx = max(-target.box.width, min(tx, state.width))
        ty = max(-target.box.height, min(ty, state.height))
        box = type(target.box)(tx, ty, target.box.width, target.box.height)
        fast = math.hypot(target.vx, target.vy) >= 80
        inner = None
        options = []
        for ray, (_, x, y, vx, vy, wall) in ray_cache.items():
            rx, ry = vx - ax, vy - ay
            moment = overlap_time(x, y, rx, ry, box, size=12)
            hit = moment is not None and moment < wall
            travel = moment if hit else 2.0
            dx, dy = box.center[0] - x - 6, box.center[1] - y - 6
            near = max(0, min(wall if hit else 1.0, (dx * rx + dy * ry) / max(1, rx * rx + ry * ry)))
            miss = math.hypot(dx - rx * near, dy - ry * near)
            utility = urgency - travel * 12 - min(hits_needed, 20) - min(miss, 200) * (.40 if hit else .15)
            if hit:
                hits[ray] += 1
                utility += 100
                if fast and travel > .28 and min(box.width, box.height) > 8:
                    if inner is None:
                        inner = type(box)(tx + 4, ty + 4, box.width - 8, box.height - 8)
                    solid = overlap_time(x, y, rx, ry, inner, size=12)
                    if solid is None or solid >= wall:
                        utility -= 10
            options.append((ray, hit, miss, travel, utility))
        candidates.append((target, options))

    result = []
    for target, options in candidates:
        best = None
        for ray, hit, miss, travel, utility in options:
            if hit:
                utility += 4 * min(3, hits[ray] - 1)
            if best is None or (hit, utility) > (best.hit, best.utility):
                best = Shot(target, ray_cache[ray][0], hit, miss, travel, utility)
        result.append(best)
    return tuple(result)

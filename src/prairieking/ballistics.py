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
    tx = target.box.center[0] + target.vx * lead
    ty = target.box.center[1] + target.vy * lead
    rays = next(rays for direction, rays in profile.shot_patterns if direction is shot.direction)
    best = float("inf")
    for ox, oy, vx, vy in rays:
        x, y = profile.sprite_x + shift[0] + ox + 6, profile.sprite_y + shift[1] + oy + 6
        rx, ry = vx - target.vx, vy - target.vy
        flight = max(0, min(1.0, ((tx - x) * rx + (ty - y) * ry) / max(1, rx * rx + ry * ry)))
        best = min(best, math.hypot(x + rx * flight - tx, y + ry * flight - ty))
    return best


def solutions(state, age=0.0, shift=(0.0, 0.0), preferred=None, *, aggressive=False,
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
    for _, rays in profile.shot_patterns:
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
            ray_cache[ray] = x, y, vx, vy, wall
    result = []
    # Count distinct targets on the same unobstructed ray, not spread pellets.
    ray_hits = {}
    alternatives = []
    for target in targets:
        dx, dy = target.box.center[0] - px, target.box.center[1] - py
        dist = math.hypot(dx, dy)
        closing = max(0.0, -(dx * target.vx + dy * target.vy) / max(1.0, dist))
        urgency = min(65.0, max(0.0, 280.0 - dist) * close_threat_weight
                      + min(closing, 240.0) * closing_speed_weight)
        hits_needed = math.ceil(max(1, target.health or 1) / profile.damage)
        tx, ty = target.box.x + target.vx * lead, target.box.y + target.vy * lead
        # Keep a constant-velocity prediction bounded to the current field.
        tx = max(-target.box.width, min(tx, state.width))
        ty = max(-target.box.height, min(ty, state.height))
        box = type(target.box)(tx, ty, target.box.width, target.box.height)
        options = []
        predictions = {}
        for direction, rays in profile.shot_patterns:
            best = (False, float("inf"), 2.0)
            for ray in rays:
                if ray in predictions:
                    candidate = predictions[ray]
                    if (not candidate[0], candidate[2] if candidate[0] else candidate[1]) < (
                            not best[0], best[2] if best[0] else best[1]):
                        best = candidate
                    continue
                x, y, vx, vy, wall = ray_cache[ray]
                relative_x, relative_y = vx - target.vx, vy - target.vy
                moment = overlap_time(x, y, relative_x, relative_y, box, size=12)
                # The game checks map collision before checking enemy collision.
                hit = moment is not None and moment < wall
                travel = moment if hit else 2.0
                denominator = relative_x ** 2 + relative_y ** 2
                near = max(0, min(1.0, ((box.center[0] - x - 6) * relative_x
                                       + (box.center[1] - y - 6) * relative_y) / max(1, denominator)))
                miss = math.hypot(x + 6 + relative_x * near - box.center[0],
                                  y + 6 + relative_y * near - box.center[1])
                candidate = hit, miss, travel
                predictions[ray] = candidate
                if (not candidate[0], candidate[2] if candidate[0] else candidate[1]) < (
                        not best[0], best[2] if best[0] else best[1]):
                    best = candidate
            if aggressive:
                for ray in rays:
                    hit, miss, travel = predictions[ray]
                    if hit:
                        ray_hits.setdefault(ray, set()).add(target.identifier)
                        utility = 100 - min(miss, 200) * .25 - travel * 12 - min(hits_needed, 20) + urgency
                        alternatives.append((Shot(target, direction, True, miss, travel, utility), ray))
            else:
                hit, miss, travel = best
                utility = (100 if hit else 0) - min(miss, 200) * .15 - travel * 12 - min(hits_needed, 20) + urgency
                options.append(Shot(target, direction, hit, miss, travel, utility))
        if options:
            result.append(max(options, key=lambda shot: (shot.hit, shot.utility)))
    if aggressive:
        ranked = {}
        for shot, ray in alternatives:
            extra = min(2, len(ray_hits[ray]) - 1)
            score = shot.utility + 2 * extra
            key = shot.target.identifier
            if key not in ranked or score > ranked[key].utility:
                ranked[key] = Shot(shot.target, shot.direction, True, shot.miss, shot.travel, score)
        return tuple(ranked.values())
    return tuple(result)

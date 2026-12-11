"""Bounded grid navigation for verified level exits and progression rewards."""

from collections import deque
from dataclasses import replace
import math

from .state import Action, Direction
from .ballistics import solutions

SHOP_CONTACT = "step into the selected item to buy"
SHOP_CONTACT_BLOCKED = "shop item contact is blocked"


class ShopDecision:
    """Buy affordable upgrades while the original shop keeps offering them."""

    # ITEM_* constants read from the supported original game assembly.
    DAMAGE_KINDS = (6, 7, 8)
    ITEMS = {0: (30, "fire speed"), 1: (30, "fire speed"), 2: (30, "fire speed"),
             3: (15, "run speed"), 4: (15, "run speed"), 5: (10, "extra life"),
             6: (40, "bullet damage"), 7: (40, "bullet damage"), 8: (40, "bullet damage"),
             9: (25, "spread pistol")}

    def __init__(self):
        self.visit = self.choice = None
        self.excluded = set()
        self._clear_choice()

    def skip_stalled_purchase(self):
        if self.choice is None:
            return False
        self._finish_choice()
        return True

    def _clear_choice(self):
        self.choice = None
        self.contact_direction = Direction.STOP
        self.contact_steps = 0

    def _finish_choice(self):
        self.excluded.add(self.choice[:3])
        self._clear_choice()

    def choose(self, state, *, command_seconds=.05):
        native = state.native
        if type(native) is not dict or not native.get("scalars", [0] * 28)[17]:
            self.visit = None
            return None
        visit = (state.run_key, *native["scalars"][2:4])
        if visit != self.visit:
            self.visit = visit
            self.excluded.clear()
            self._clear_choice()
        offers = native.get("store", ())
        lives, coins = native["scalars"][:2]
        note = ""
        if self.choice is not None and coins < self.choice[3]:
            note = "shop purchase observed; "
            self._finish_choice()

        def priority(o):
            value = self.ITEMS[o["kind"]][0]
            if o["kind"] == 5 and lives <= 1:
                value = 100
            elif o["kind"] in self.DAMAGE_KINDS and native["scalars"][7] <= 1:
                value += 10
            elif 0 <= o["kind"] <= 2 and native["scalars"][9] == 0:
                value += 5
            elif o["kind"] in (3, 4) and native["scalars"][8] == 0 and native["scalars"][2] > 0:
                value += 20
            return value, -o["price"], -o["kind"]

        while True:
            action, reason = self._approach(state, offers, coins, command_seconds, priority)
            if action is not None:
                return replace(action, reason=note + action.reason)
            note += reason
            self._finish_choice()

    def _leave_shop(self, state, offers):
        route = exit_action(state)
        if route.move is not Direction.STOP or not offers:
            return route
        # Shop items are soft avoidance zones, not solid walls. If the player
        # ends up inside an excluded/skipped product box, drop those virtual
        # boxes first (keeping solid map tiles and the merchant), then drop all
        # product boxes if still completely boxed in.
        excluded_points = {(x, y) for _, x, y in self.excluded}
        all_points = {(o["x"], o["y"]) for o in offers}
        for points in (excluded_points, all_points):
            if not points:
                continue
            obstacles = tuple(
                o for o in state.obstacles
                if not any(abs(o.center[0] - px) < 1 and abs(o.center[1] - py) < 1 for px, py in points))
            candidate = exit_action(replace(state, obstacles=obstacles))
            if candidate.move is not Direction.STOP:
                return candidate
        return route

    def _approach(self, state, offers, coins, command_seconds, priority):
        if self.choice is None:
            scalars = state.native["scalars"]
            available = [o for o in offers if o["kind"] in self.ITEMS
                         and (o["kind"], o["x"], o["y"]) not in self.excluded]
            affordable = [o for o in available if 0 <= o["price"] <= coins
                          and (o["kind"] != 5 or scalars[0] <= 1)]
            next_damage_price = min((o["price"] for o in available
                                     if o["kind"] in self.DAMAGE_KINDS and o["price"] > coins), default=None)
            skip_reason = "no affordable supported upgrade"
            if next_damage_price is not None and coins >= next_damage_price * 0.5:
                reserve = next_damage_price * 0.5
                first_upgrades = set()
                if scalars[9] == 0:
                    first_upgrades.add(0)
                if scalars[2] > 0 and scalars[8] == 0:
                    first_upgrades.add(3)
                affordable = [o for o in affordable if o["kind"] == 5
                              or (o["kind"] in first_upgrades and coins - o["price"] >= reserve)]
                skip_reason = f"saving coins for bullet damage (price={next_damage_price}, coins={coins})"
            if not affordable:
                route = self._leave_shop(state, offers)
                return replace(route, reason=f"shop skip: {skip_reason}; follow exit; {route.reason}"), ""
            selected = max(affordable, key=priority)
            self.choice = selected["kind"], selected["x"], selected["y"], coins
        kind, x, y, _ = self.choice
        offer = next((o for o in offers if (o["kind"], o["x"], o["y"]) == (kind, x, y)), None)
        if offer is None:
            return None, "shop selection no longer offered; "
        if offer["price"] > coins:
            return None, "shop price changed; "
        contacting = self.contact_direction is not Direction.STOP
        if contacting and self.contact_steps == 0:
            return None, "shop skip: contact attempt ended without purchase; "
        # Keep every other product/merchant blocking; only approach the choice.
        obstacles = tuple(o for o in state.obstacles if not (
            abs(o.center[0] - x) < 1 and abs(o.center[1] - y) < 1))
        speed = state.combat.move_speed if state.combat is not None else 180
        route = exit_action(replace(state, obstacles=obstacles, destination=(x, y),
                                    exit_direction=Direction.STOP), contact_step=speed * command_seconds,
                            contact_direction=self.contact_direction)
        if route.reason == SHOP_CONTACT_BLOCKED or (contacting and route.move is Direction.STOP):
            return None, "shop skip: contact path became blocked; "
        if route.reason == SHOP_CONTACT:
            if not contacting:
                self.contact_direction = route.move
                self.contact_steps = 3
            self.contact_steps -= 1
        return replace(route, valid_for=command_seconds,
                       reason=f"shop select {self.ITEMS[kind][1]}: type={kind}, price={offer['price']}, "
                              f"coins={coins}, target=({x:g}, {y:g}); {route.reason}"), ""


def firing_destination(state, target, age=0.0, *, excluded=()):
    """Nearest reachable tile with a real clear shot; bounded to the native grid."""
    if state.player is None or state.combat is None or state.tile_size <= 0:
        return None
    tile = state.tile_size
    columns, rows = state.width // tile, state.height // tile
    if not 0 < columns * rows <= 1024:
        return None
    x, y = state.player.box.center
    margin = max(state.player.box.width, state.player.box.height) / 2 + 3
    skipped = set(excluded) if excluded else ()

    def clear(px, py):
        if not (margin <= px <= state.width - margin and margin <= py <= state.height - margin):
            return False
        if any(o.x - margin <= px <= o.x + o.width + margin
               and o.y - margin <= py <= o.y + o.height + margin for o in state.obstacles):
            return False
        return all(math.hypot(px - t.box.center[0] - t.vx * dt,
                              py - t.box.center[1] - t.vy * dt)
                   > state.player.box.radius * 3 + t.box.radius
                   for t in state.enemies + state.bullets for dt in (0, .125, .25))

    start = (min(columns - 1, max(0, int(x // tile))), min(rows - 1, max(0, int(y // tile))))
    queue, visited = deque([start]), {start}
    profile = replace(state, enemies=(target,))
    while queue:
        cx, cy = queue.popleft()
        px, py = (cx + .5) * tile, (cy + .5) * tile
        if (px, py) not in skipped and clear(px, py):
            shots = solutions(profile, age, shift=(px - x, py - y))
            if shots and shots[0].hit:
                return px, py
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if (0 <= nx < columns and 0 <= ny < rows and (nx, ny) not in visited
                    and clear((nx + .5) * tile, (ny + .5) * tile)):
                visited.add((nx, ny))
                queue.append((nx, ny))
    return None


def exit_action(state, *, contact_step=None, contact_direction=Direction.STOP, clearance=1, arrival_radius=None):
    if state.player is None or state.destination is None or state.tile_size <= 0:
        return Action(reason="waiting for a verified exit")
    tile = state.tile_size
    columns, rows = state.width // tile, state.height // tile
    if not 0 < columns * rows <= 1024:
        return Action(reason="unsupported exit grid")
    x, y = state.player.box.center
    gx, gy = state.destination
    margin_x = state.player.box.width / 2 + clearance
    margin_y = state.player.box.height / 2 + clearance
    padded = tuple((o.x - margin_x, o.x + o.width + margin_x,
                    o.y - margin_y, o.y + o.height + margin_y) for o in state.obstacles)

    def cell(px, py):
        return min(columns - 1, max(0, int(px // tile))), min(rows - 1, max(0, int(py // tile)))

    def clear(px, py):
        return not any(left < px < right and top < py < bottom
                       for left, right, top, bottom in padded)

    def clear_leg(ax, ay, bx, by):
        """Check the complete cardinal leg, allowing escape from existing padding."""
        for left, right, top, bottom in padded:
            depth = max(0.0, min(ax - left, right - ax, ay - top, bottom - ay))
            # The current point may touch a padded wall. Forbid deeper entry,
            # rather than rejecting safe motion away from or along that wall.
            if (min(ax, bx) < right - depth and max(ax, bx) > left + depth
                    and min(ay, by) < bottom - depth and max(ay, by) > top + depth):
                return False
        return True

    def contact_action(directions):
        for direction in directions:
            mx, my = direction.value
            if clear_leg(x, y, x + mx * contact_step, y + my * contact_step):
                return Action(direction, reason=SHOP_CONTACT)
        return Action(reason=SHOP_CONTACT_BLOCKED)

    if contact_direction is not Direction.STOP:
        return contact_action((contact_direction,))

    def connect(a, b, horizontal_first):
        """Return the first waypoint of a fully clear, at most two-leg link."""
        ax, ay = a
        bx, by = b
        corners = ((bx, ay), (ax, by)) if horizontal_first else ((ax, by), (bx, ay))
        for corner in corners:
            if clear_leg(ax, ay, *corner) and clear_leg(*corner, bx, by):
                return b if corner == a else corner
        return None

    start, goal = cell(x, y), cell(gx, gy)

    def point(node):
        # Products/rewards need their real contact point, not the centre of
        # their tile: that centre can lie inside a neighbouring shop obstacle.
        if node == start:
            return x, y
        if node == goal:
            return gx, gy
        return (node[0] + .5) * tile, (node[1] + .5) * tile

    start_clear = clear(x, y)

    def link(node, neighbor):
        horizontal_first = neighbor[0] != node[0]
        if node == start and not start_clear:
            # Retain initial clearance recovery before taking the main leg.
            horizontal_first = not horizontal_first
        return connect(point(node), point(neighbor), horizontal_first)

    if not clear(gx, gy):
        return Action(reason="destination is blocked by player clearance")
    queue, previous = deque([start]), {start: None}
    while queue and goal not in previous:
        cx, cy = queue.popleft()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if (0 <= nx < columns and 0 <= ny < rows and (nx, ny) not in previous
                    and clear(*point((nx, ny)))
                    and link((cx, cy), (nx, ny)) is not None):
                previous[nx, ny] = (cx, cy)
                queue.append((nx, ny))
    if goal not in previous:
        return Action(reason="exit route is blocked; waiting for the map to open")
    if goal == start:
        waypoint = connect((x, y), (gx, gy), abs(gx - x) > abs(gy - y))
        radius = tile / 5 if arrival_radius is None else arrival_radius
        if waypoint is not None and math.hypot(gx - x, gy - y) <= radius:
            if contact_step is None:
                return Action(state.exit_direction, reason="cross the verified level exit")
            # Choose the initial crossing direction toward the real item.
            # ShopDecision then holds it across the grid centre.
            dx, dy = gx - x, gy - y
            directions = (Direction.RIGHT, Direction.LEFT, Direction.DOWN, Direction.UP)
            return contact_action(sorted(directions, key=lambda d: dx * d.value[0] + dy * d.value[1], reverse=True))
    else:
        first_step = goal
        while previous[first_step] != start:
            first_step = previous[first_step]
        waypoint = link(start, first_step)
    if waypoint is None:
        return Action(reason="exit alignment is blocked by player clearance")
    tx, ty = waypoint
    dx, dy = tx - x, ty - y
    direction = (Direction.RIGHT if dx > 0 else Direction.LEFT) if abs(dx) > abs(dy) else (
        Direction.DOWN if dy > 0 else Direction.UP)
    return Action(direction, reason=f"follow the verified exit route; waypoint=({tx:g}, {ty:g})")

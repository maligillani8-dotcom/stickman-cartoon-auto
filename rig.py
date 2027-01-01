"""
Procedural stickman rig: real movement (walk, run, dig, sit, laugh, fall ...) drawn by code.
Backgrounds come from AI, the characters are drawn here, so they always look the same
and they really move.  Frames are drawn at 2x and downscaled for smooth edges.
"""
import math

from PIL import Image, ImageDraw

FW, FH, SS = 720, 1280, 2          # frame size (later scaled to 1080x1920) and supersampling
SC = 1.2                           # overall character size

ACTIONS = ["idle", "walk", "run", "sneak", "wave", "point", "dig", "sit",
           "laugh", "surprised", "jump", "fall", "angry", "cry"]
MOODS = ["happy", "laugh", "surprised", "angry", "smug", "sad", "dizzy"]
LOCOMOTION = {"walk", "run", "sneak"}

COLOR_RGB = {
    "golden": (255, 193, 7), "yellow": (255, 214, 0), "red": (229, 57, 53),
    "blue": (30, 136, 229), "green": (67, 160, 71), "orange": (251, 140, 0),
    "pink": (236, 64, 122), "purple": (142, 36, 170),
}
INK = (20, 20, 20, 255)


def make_spec(who: str, color: str) -> dict:
    """who = 'black' or the rival colour name."""
    if who.lower() == "black":
        return {"shirt": (28, 28, 28), "shoe": (35, 35, 35), "sole": (245, 245, 245)}
    rgb = COLOR_RGB.get(color.lower(), (255, 193, 7))
    return {"shirt": rgb, "shoe": rgb, "sole": (250, 250, 250)}


# ------------------------------------------------------------------ poses
BASE = dict(lean=0, head=0, la_u=0, la_l=0, ra_u=0, ra_l=0, ll_u=0, ll_l=0,
            rl_u=0, rl_l=0, rot=0, lift=0, mood="happy", prop=None, chair=False, shovel_a=25)


def _clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def pose_for(action: str, t: float, mood: str = None) -> dict:
    p = dict(BASE)
    s, c, pi = math.sin, math.cos, math.pi
    if action == "walk":
        ph = t * 2 * pi / 0.8
        p.update(ll_u=30 * s(ph), rl_u=-30 * s(ph),
                 ll_l=-50 * max(0, c(ph)), rl_l=-50 * max(0, -c(ph)),
                 la_u=-28 * s(ph), ra_u=28 * s(ph), la_l=18, ra_l=18,
                 lean=5 + 1.8 * s(ph * 2))
    elif action == "run":
        ph = t * 2 * pi / 0.5
        p.update(ll_u=50 * s(ph), rl_u=-50 * s(ph),
                 ll_l=-100 * max(0, c(ph)), rl_l=-100 * max(0, -c(ph)),
                 la_u=-55 * s(ph), ra_u=55 * s(ph), la_l=85, ra_l=85,
                 lean=16 + 2 * s(ph), lift=8 * abs(s(ph)))
    elif action == "sneak":
        ph = t * 2 * pi / 1.2
        p.update(ll_u=22 + 16 * s(ph), rl_u=22 - 16 * s(ph),
                 ll_l=-45, rl_l=-45, la_u=-15, ra_u=20,
                 la_l=40 + 5 * s(ph), ra_l=40 - 5 * s(ph),
                 lean=22 + 2 * s(ph), head=-12, mood="smug")
    elif action == "wave":
        p.update(ra_u=150 + 7 * s(t * 2.2), ra_l=28 * s(t * 9),
                 la_u=-8, la_l=12, ll_u=2 * s(t * 2), rl_u=-2 * s(t * 2))
    elif action == "point":
        gesture = 0.5 + 0.5 * s(t * 2.8)
        p.update(ra_u=88 + 8 * gesture, ra_l=3, la_u=-12 + 3 * s(t * 2),
                 la_l=16, lean=4 + 2 * s(t * 2.8),
                 ll_u=2 * s(t * 2), rl_u=-2 * s(t * 2), head=-3 * s(t * 2.8),
                 mood="smug")
    elif action == "dig":
        ph = t * 2 * pi / 1.1
        p.update(lean=22 + 12 * s(ph), ra_u=40, ra_l=30, la_u=25, la_l=35,
                 ll_u=14, ll_l=-26, rl_u=-12, rl_l=-18, prop="shovel",
                 shovel_a=20 + 22 * max(0, s(ph)))
    elif action == "sit":
        sip = 0.5 + 0.5 * s(t * 2 * pi / 2.6)
        p.update(lean=-18 + 2 * s(t * 1.8), ll_u=88, ll_l=-88,
                 rl_u=84, rl_l=-84, la_u=38, la_l=14,
                 ra_u=48, ra_l=55 + 55 * sip, head=8 + 2 * s(t * 1.8),
                 chair=True, prop="drink", mood="smug")
    elif action == "laugh":
        p.update(lean=-8 + 6 * s(t * 12), head=-14 + 3 * s(t * 12),
                 la_u=45 + 5 * s(t * 12), la_l=75, ra_u=45 - 5 * s(t * 12),
                 ra_l=75, ll_u=6, rl_u=-6, lift=5 * abs(s(t * 10)), mood="laugh")
    elif action == "surprised":
        q = _clamp(t / 0.48)
        pop = s(q * pi)
        tremble = max(0.0, (t - 0.48)) * 2.0
        p.update(lift=62 * pop + 2.5 * abs(s(t * 18)) * _clamp(tremble),
                 la_u=148 + 3 * s(t * 18), ra_u=148 - 3 * s(t * 18),
                 la_l=15, ra_l=15, ll_u=18 * pop, ll_l=-30 * pop,
                 rl_u=-14 * pop, rl_l=-30 * pop,
                 lean=-4 - 10 * pop + 1.5 * s(t * 15),
                 head=-5 * s(t * 14), mood="surprised")
    elif action == "jump":
        lift = 85 * abs(s(t * pi / 0.45))
        air = _clamp(lift / 30)
        p.update(lift=lift, la_u=150, ra_u=150, la_l=10, ra_l=10,
                 ll_u=25 * air, ll_l=-45 * air, rl_u=-15 * air, rl_l=-45 * air)
    elif action == "fall":
        q = _clamp(t / 0.62)
        e = q * q * (3 - 2 * q)
        bounce = 5 * math.exp(-max(0.0, t - 0.62) * 5) * s(max(0.0, t - 0.62) * 13)
        p.update(rot=88 * e + bounce, la_u=112 * e, ra_u=72 * e,
                 la_l=10 + 8 * abs(s(t * 7)), ra_l=10 + 8 * abs(s(t * 7)),
                 ll_u=25 * e, rl_u=-10 * e, lift=max(0, 10 * math.exp(-t * 5) * s(t * 15)),
                 mood="surprised" if q < 1 else "dizzy")
    elif action == "angry":
        p.update(lean=8 + 2 * s(t * 5), ra_u=118 + 16 * s(t * 13),
                 ra_l=42 + 8 * abs(s(t * 13)), la_u=-8 + 4 * s(t * 5),
                 la_l=15, lift=5 * max(0, s(t * 7)), head=4 * s(t * 5),
                 mood="angry")
    elif action == "cry":
        p.update(head=20 + 2 * s(t * 4), lean=10 + 2 * s(t * 10),
                 la_u=55 + 4 * s(t * 7), la_l=105, ra_u=55 - 4 * s(t * 7),
                 ra_l=105, mood="sad")
    else:
        breath = s(t * 2.2)
        p.update(lean=1.5 * breath, head=1.2 * s(t * 1.6),
                 la_u=-6 + 3 * s(t * 2), ra_u=6 - 3 * s(t * 2),
                 la_l=12 + 1.5 * breath, ra_l=12 - 1.5 * breath,
                 ll_u=3 + 1.5 * s(t * 1.4), rl_u=-3 - 1.5 * s(t * 1.4))
    if mood in MOODS:
        p["mood"] = mood
    return p

# ------------------------------------------------------------------ skeleton
def skeleton(pose: dict, f: int, x: float, ground: float) -> dict:
    k = SC

    def v(a, L):
        r = math.radians(a)
        return (f * math.sin(r) * L, math.cos(r) * L)

    def add(a, b):
        return (a[0] + b[0], a[1] + b[1])

    hip = (0.0, 0.0)
    tr = math.radians(pose["lean"])
    tv = (f * math.sin(tr), -math.cos(tr))
    neck = (tv[0] * 92 * k, tv[1] * 92 * k)
    sho = (tv[0] * 92 * k * 0.9, tv[1] * 92 * k * 0.9)
    hr = 52 * k
    ha = math.radians(pose["lean"] + pose["head"])
    head = (neck[0] + f * math.sin(ha) * hr, neck[1] - math.cos(ha) * hr)

    pts = {"hip": hip, "sho": sho, "neck": neck, "head": head}
    for side in ("l", "r"):
        au, al = pose[f"{side}a_u"], pose[f"{side}a_l"]
        e = add(sho, v(au, 52 * k))
        pts[f"{side}a_e"] = e
        pts[f"{side}a_h"] = add(e, v(au + al, 50 * k))
        lu, ll = pose[f"{side}l_u"], pose[f"{side}l_l"]
        kn = add(hip, v(lu, 64 * k))
        pts[f"{side}l_k"] = kn
        pts[f"{side}l_a"] = add(kn, v(lu + ll, 64 * k))

    phi = -f * math.radians(pose["rot"])
    if phi:
        sn, co = math.sin(phi), math.cos(phi)
        pts = {n: (p[0] * co - p[1] * sn, p[0] * sn + p[1] * co) for n, p in pts.items()}

    low = max(pts["ll_a"][1] + 9 * k, pts["rl_a"][1] + 9 * k,
              pts["la_h"][1] + 8 * k, pts["ra_h"][1] + 8 * k,
              pts["head"][1] + hr, pts["hip"][1] + 8 * k)
    dy = ground - pose["lift"] - low
    pts = {n: (p[0] + x, p[1] + dy) for n, p in pts.items()}
    pts["_phi"] = phi
    return pts


# ------------------------------------------------------------------ drawing
def _face(d, head, hr, f, mood, t, ang, S, talking=None, mouth_curve=None):
    def T(ox, oy):
        x, y = f * ox * hr, oy * hr
        sn, co = math.sin(ang), math.cos(ang)
        return ((head[0] + x * co - y * sn) * S, (head[1] + x * sn + y * co) * S)

    w = max(2, int(0.055 * hr * S))
    blink = mood in ("happy", "smug", "sad", "angry") and (t % 3.2) < 0.12
    eyes = [(0.14, -0.12), (0.56, -0.12)]

    for ox, oy in eyes:
        cx, cy = T(ox, oy)
        rx, ry = 0.075 * hr * S, 0.125 * hr * S
        if blink or mood == "smug":
            d.line([(cx - rx * 1.4, cy), (cx + rx * 1.4, cy)], fill=INK, width=w)
        elif mood == "laugh":
            d.arc((cx - rx * 1.6, cy - ry * 1.2, cx + rx * 1.6, cy + ry * 1.2), 200, 340, fill=INK, width=w)
        elif mood == "surprised":
            r = 0.17 * hr * S
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255), outline=INK, width=max(2, w // 2))
            d.ellipse((cx - r * .4, cy - r * .4, cx + r * .4, cy + r * .4), fill=INK)
        elif mood == "dizzy":
            r = 0.1 * hr * S
            d.line([(cx - r, cy - r), (cx + r, cy + r)], fill=INK, width=w)
            d.line([(cx - r, cy + r), (cx + r, cy - r)], fill=INK, width=w)
        else:
            d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=INK)
            if mood == "sad" and ox > 0.3:
                d.ellipse((cx - rx * .8, cy + ry * 1.6, cx + rx * .8, cy + ry * 3.6), fill=(90, 170, 255, 255))

    if mood == "angry":
        for (ox, oy), sg in zip(eyes, (-1, 1)):
            cx, cy = T(ox, oy)
            d.line([(cx - sg * 0.16 * hr * S, cy - 0.30 * hr * S), (cx + sg * 0.16 * hr * S, cy - 0.17 * hr * S)],
                   fill=INK, width=w)
    if mood == "sad":
        for (ox, oy), sg in zip(eyes, (-1, 1)):
            cx, cy = T(ox, oy)
            d.line([(cx - sg * 0.16 * hr * S, cy - 0.17 * hr * S), (cx + sg * 0.16 * hr * S, cy - 0.30 * hr * S)],
                   fill=INK, width=w)

    mx, my = T(0.36, 0.40)
    a, b = 0.26 * hr * S, 0.17 * hr * S
    # Continuous mouth curves from Cartoon Lip Sync take priority when available.
    if mouth_curve is not None:
        jaw = _clamp(float(mouth_curve.get("jawOpen", 0.0)))
        rounded = _clamp(float(mouth_curve.get("lipRound", 0.0)))
        closed = _clamp(float(mouth_curve.get("lipClose", 0.0)))
        opening = jaw * (1.0 - 0.78 * closed)
        if opening > 0.08:
            mouth_w = a * (0.48 + 0.52 * (1.0 - rounded))
            mouth_h = b * (0.12 + 0.88 * opening)
            if rounded > 0.58:
                mouth_w *= 0.78
                mouth_h *= 1.08
            d.ellipse((mx - mouth_w * 0.52, my - mouth_h, mx + mouth_w * 0.52, my + mouth_h),
                      fill=INK)
        elif mood in ("happy", "smug"):
            d.arc((mx - a, my - b, mx + a, my + b), 20, 160, fill=INK, width=w)
        elif mood == "laugh":
            d.chord((mx - a, my - b * 1.3, mx + a, my + b * 1.3), 0, 180, fill=INK)
        elif mood in ("surprised", "dizzy"):
            d.ellipse((mx - a * .45, my - b * .9, mx + a * .45, my + b * .9), fill=INK)
        else:
            d.arc((mx - a, my - b * .2, mx + a, my + b * 1.8), 200, 340, fill=INK, width=w)
    else:
        # Safe fallback keeps the current animation when the optional CLI is unavailable.
        if talking is None:
            talking = (math.sin(t * 11.5) + 0.38 * math.sin(t * 19.0)) > 0.12
        else:
            talking = bool(talking) and ((math.sin(t * 11.5) + 0.38 * math.sin(t * 19.0)) > -0.15)
        if talking:
            open_h = b * (0.62 + 0.38 * abs(math.sin(t * 8.0)))
            d.ellipse((mx - a * 0.52, my - open_h, mx + a * 0.52, my + open_h),
                      fill=INK)
        elif mood in ("happy", "smug"):
            d.arc((mx - a, my - b, mx + a, my + b), 20, 160, fill=INK, width=w)
        elif mood == "laugh":
            d.chord((mx - a, my - b * 1.3, mx + a, my + b * 1.3), 0, 180, fill=INK)
        elif mood in ("surprised", "dizzy"):
            d.ellipse((mx - a * .45, my - b * .9, mx + a * .45, my + b * .9), fill=INK)
        else:
            d.arc((mx - a, my - b * .2, mx + a, my + b * 1.8), 200, 340, fill=INK, width=w)


def draw_actor(d, spec, pose, f, x, ground, t):
    S, k = SS, SC
    pts = skeleton(pose, f, x, ground)
    P = lambda p: (p[0] * S, p[1] * S)

    def limb(a, b, w, col):
        d.line([P(a), P(b)], fill=col, width=int(w * S))
        r = w * S / 2
        for q in (a, b):
            px, py = P(q)
            d.ellipse((px - r, py - r, px + r, py + r), fill=col)

    black = INK
    shirt = spec["shirt"] + (255,)

    # shadow
    d.ellipse(((x - 75 * k) * S, (ground - 8) * S, (x + 75 * k) * S, (ground + 14 * k) * S), fill=(0, 0, 0, 70))

    # chair (behind the body)
    if pose["chair"]:
        hx, hy = pts["hip"]
        back_top = (hx - f * 105 * k, hy - 125 * k)
        seat_b = (hx - f * 40 * k, hy + 14 * k)
        seat_f = (hx + f * 105 * k, hy + 14 * k)
        gray = (110, 110, 120, 255)
        limb(seat_b, back_top, 12 * k, (66, 165, 245, 255))
        limb(seat_b, seat_f, 14 * k, (255, 202, 40, 255))
        limb(seat_f, (seat_f[0] - f * 8 * k, ground), 7 * k, gray)
        limb(seat_b, (seat_b[0] - f * 30 * k, ground), 7 * k, gray)

    # far arm + legs
    limb(pts["la_e"], pts["la_h"], 9 * k, black)
    limb(pts["sho"], pts["la_e"], 9 * k, black)
    for side in ("l", "r"):
        limb(pts["hip"], pts[f"{side}l_k"], 10 * k, black)
        limb(pts[f"{side}l_k"], pts[f"{side}l_a"], 10 * k, black)
        ax, ay = pts[f"{side}l_a"]
        sx, sy = ax + f * 13 * k, ay + 5 * k
        d.ellipse(((sx - 21 * k) * S, (sy - 6 * k) * S, (sx + 21 * k) * S, (sy + 11 * k) * S), fill=spec["sole"] + (255,), outline=black, width=int(2.5 * S))
        d.ellipse(((sx - 21 * k) * S, (sy - 11 * k) * S, (sx + 21 * k) * S, (sy + 6 * k) * S), fill=spec["shoe"] + (255,), outline=black, width=int(2.5 * S))

    # clean stick-figure body: bold continuous black limbs, no bulky coloured torso.
    hx, hy = pts["hip"]
    sx, sy = pts["sho"]
    limb(pts["sho"], pts["hip"], 15 * k, black)
    # shoulders and hip joints are rounded for a smooth, connected silhouette.
    for joint in (pts["sho"], pts["hip"]):
        jx, jy = P(joint)
        jr = 9 * k * S
        d.ellipse((jx-jr,jy-jr,jx+jr,jy+jr),fill=black)
    # Arms are simple tapered-looking stick limbs with clear elbow articulation.
    limb(pts["sho"], pts["la_e"], 12 * k, black)
    limb(pts["la_e"], pts["la_h"], 12 * k, black)
    limb(pts["sho"], pts["ra_e"], 12 * k, black)
    limb(pts["ra_e"], pts["ra_h"], 12 * k, black)
    for side in ("l", "r"):
        hx2, hy2 = P(pts[f"{side}a_h"])
        r = 10 * k * S
        d.ellipse((hx2-r,hy2-r,hx2+r,hy2+r),fill=black)

    # props
    rh = pts["ra_h"]
    if pose["prop"] == "shovel":
        a = math.radians(pose["shovel_a"])
        L = max(60, (ground - rh[1]) / max(0.4, math.cos(a)))
        tip = (rh[0] + f * math.sin(a) * L, rh[1] + math.cos(a) * L)
        top = (rh[0] - f * math.sin(a) * 40 * k, rh[1] - math.cos(a) * 40 * k)
        limb(top, tip, 8 * k, (139, 90, 43, 255))
        bl = (tip[0] + f * math.sin(a) * 26 * k, tip[1] + math.cos(a) * 26 * k)
        limb(tip, bl, 30 * k, (150, 160, 170, 255))
        if pose["lift"] == 0 and math.sin(t * 2 * math.pi / 1.1) > 0.3:
            mx, my = P((tip[0] + f * 36 * k, ground - 6 * k))
            d.ellipse((mx - 34 * k * S, my - 14 * k * S, mx + 34 * k * S, my + 14 * k * S), fill=(214, 170, 90, 255))
    elif pose["prop"] == "drink":
        gx, gy = rh
        d.rectangle(P((gx - 12 * k, gy - 30 * k)) + P((gx + 12 * k, gy + 8 * k)), fill=(255, 152, 0, 255), outline=black, width=int(2 * S))
        limb((gx + f * 2 * k, gy - 30 * k), (gx + f * 14 * k, gy - 52 * k), 4 * k, (233, 30, 99, 255))

    # head
    hd = pts["head"]
    hr = 52 * k
    d.ellipse(((hd[0] - hr) * S, (hd[1] - hr) * S, (hd[0] + hr) * S, (hd[1] + hr) * S),
              fill=(255, 255, 255, 255), outline=black, width=int(4 * S))
    ang = f * math.radians(pose["lean"] + pose["head"]) + pts["_phi"]
    _face(d, hd, hr, f, pose["mood"], t, ang, S, pose.get("talking"), pose.get("mouth_curve"))


# ------------------------------------------------------------------ scene renderer
def _ease(q):
    q = _clamp(q)
    return q * q * (3 - 2 * q)


def _sample_mouth_curve(data: dict, t: float):
    """Interpolate the named Cartoon Lip Sync channels at time t."""
    if not data:
        return None
    samples = data.get("curves") or []
    if not samples:
        return None

    # The CLI explicitly provides channel order. Do not assume that the
    # three values are always stored as jawOpen, lipRound, lipClose.
    channels = data.get("channels") or ("jawOpen", "lipRound", "lipClose")
    if isinstance(channels, dict):
        channel_index = {str(name): int(index) for name, index in channels.items()}
    else:
        channel_index = {str(name): index for index, name in enumerate(channels)}
    required = ("jawOpen", "lipRound", "lipClose")
    if any(name not in channel_index for name in required):
        raise ValueError(f"Unsupported Cartoon Lip Sync channel order: {channels}")

    rate = float(data.get("rate_hz", 50.0))
    position = max(0.0, t * rate - 0.5)
    left = min(int(position), len(samples) - 1)
    right = min(left + 1, len(samples) - 1)
    fraction = max(0.0, min(1.0, position - left))
    a_row, b_row = samples[left], samples[right]
    return {
        name: float(a_row[channel_index[name]]) * (1.0 - fraction)
        + float(b_row[channel_index[name]]) * fraction
        for name in required
    }


def render_scene(bg: Image.Image, actors: list, ground_frac: float, dur: float, fps: int, write):
    """
    bg: RGBA image FWxFH.  actors: [{spec, action, x0, x1, facing, mood}]  (x as 0..1 fraction)
    write(bytes) receives raw rgb24 frames.
    """
    ground = ground_frac * FH
    for i in range(int(dur * fps)):
        t = i / fps
        layer = Image.new("RGBA", (FW * SS, FH * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for a in actors:
            if a["action"] in LOCOMOTION:
                x = a["x0"] + (a["x1"] - a["x0"]) * _ease(t / max(dur - 0.3, 0.5))
            else:
                x = a["x0"]
            pose = pose_for(a["action"], t, a.get("mood"))
            if "talk_intervals" in a:
                active_speaker = any(begin <= t <= finish for begin, finish in a["talk_intervals"])
                pose["talking"] = active_speaker
                if active_speaker and a.get("mouth_curves"):
                    pose["mouth_curve"] = _sample_mouth_curve(a["mouth_curves"], t)
            draw_actor(d, a["spec"], pose, a["facing"], x * FW, ground, t)
        # alpha_composite requires both source and overlay to be RGBA.
        frame = bg.convert("RGBA")
        frame.alpha_composite(layer.reduce(SS).convert("RGBA"))
        write(frame.convert("RGB").tobytes())

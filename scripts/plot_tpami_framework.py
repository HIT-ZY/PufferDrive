#!/usr/bin/env python3
"""Generate publication-grade IEEE TPAMI overview figure for PufferDrive Sparse MoE-Transformer.

Outputs:
  - docs/figures/tpami_moe_transformer_framework.pdf  (True vector PDF for LaTeX \\includegraphics)
  - docs/figures/tpami_moe_transformer_framework.svg  (Editable vector SVG for Illustrator / Inkscape)
  - docs/figures/tpami_moe_transformer_framework.png  (High-DPI raster preview, 3x scale = 4320x2268)
"""

import math
from pathlib import Path
import cairo


WIDTH = 1440
HEIGHT = 756

# Fonts installed on system (metric-compatible with Helvetica & Times New Roman)
FONT_SANS = "Liberation Sans"
FONT_SERIF = "Liberation Serif"
FONT_MONO = "Liberation Mono"
FONT_MATH = "Noto Sans Math"


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


# Academic TPAMI / Nature-inspired muted palette
PAL = {
    "bg": "#FFFFFF",
    "panel_fill": "#F8FAFC",
    "panel_stroke": "#CBD5E1",
    "panel_header": "#0F172A",
    "text_dark": "#0F172A",
    "text_mid": "#334155",
    "text_muted": "#64748B",
    "arrow": "#334155",
    "arrow_accent": "#1E40AF",
    # Ego / Simulator (Steel Navy)
    "ego_fill": "#EBF3FC",
    "ego_fill2": "#DBEAFE",
    "ego_stroke": "#2563EB",
    "ego_dark": "#1E3A8A",
    # Partner (Emerald Teal)
    "part_fill": "#E6F6F3",
    "part_stroke": "#0D9488",
    "part_dark": "#115E59",
    # Road (Warm Ochre / Amber)
    "road_fill": "#FEF5E7",
    "road_stroke": "#D97706",
    "road_dark": "#92400E",
    # Spatial Fusion / Encoder
    "enc_fill": "#F1F5F9",
    "enc_stroke": "#475569",
    # Transformer / Attention (Indigo)
    "attn_fill": "#EEF2FF",
    "attn_stroke": "#4F46E5",
    "attn_dark": "#312E81",
    # Sparse MoE (Hero Coral / Terracotta)
    "moe_bg": "#FFF8F6",
    "moe_border": "#E11D48",
    "moe_fill": "#FFE4E6",
    "moe_stroke": "#E11D48",
    "moe_dark": "#881337",
    "exp_active_fill": "#FFF1F2",
    "exp_active_stroke": "#E11D48",
    "exp_idle_fill": "#F8FAFC",
    "exp_idle_stroke": "#94A3B8",
    # Readout / Heads (Royal Violet & Cyan)
    "head_fill": "#F5F3FF",
    "head_stroke": "#7C3AED",
    "head_dark": "#4C1D95",
    "val_fill": "#ECFEFF",
    "val_stroke": "#0891B2",
    "val_dark": "#164E63",
    # Bottom System Loop
    "loop_fill": "#F8FAFC",
    "loop_stroke": "#94A3B8",
    "ppo_fill": "#EFF6FF",
    "ppo_stroke": "#2563EB",
    "eval_fill": "#F0FDF4",
    "eval_stroke": "#16A34A",
    "eval_dark": "#14532D",
}


def set_color(ctx, key_or_hex, alpha=1.0):
    hx = PAL.get(key_or_hex, key_or_hex)
    r, g, b = hex_rgb(hx)
    ctx.set_source_rgba(r, g, b, alpha)


def rounded_path(ctx, x, y, w, h, r=6):
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_box(
    ctx,
    x,
    y,
    w,
    h,
    r=6,
    fill="#FFFFFF",
    stroke="#CBD5E1",
    lw=1.2,
    dash=None,
    shadow=False,
    fill_alpha=1.0,
):
    if shadow:
        ctx.save()
        rounded_path(ctx, x + 1.5, y + 2.0, w, h, r)
        set_color(ctx, "#0F172A", 0.055)
        ctx.fill()
        ctx.restore()
    if fill is not None:
        rounded_path(ctx, x, y, w, h, r)
        set_color(ctx, fill, fill_alpha)
        ctx.fill()
    if stroke is not None and lw > 0:
        ctx.save()
        rounded_path(ctx, x, y, w, h, r)
        set_color(ctx, stroke)
        ctx.set_line_width(lw)
        if dash:
            ctx.set_dash(dash)
        ctx.stroke()
        ctx.restore()


def select_font(ctx, family=FONT_SANS, size=14, bold=False, italic=False):
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)


def draw_text(
    ctx,
    x,
    y,
    text,
    size=14,
    color="text_dark",
    family=FONT_SANS,
    bold=False,
    italic=False,
    align="left",
    valign="baseline",
):
    ctx.save()
    select_font(ctx, family, size, bold, italic)
    xb, yb, tw, th, xa, _ = ctx.text_extents(text)
    ascent, descent, _, _, _ = ctx.font_extents()
    if align == "center":
        tx = x - (xb + tw / 2.0)
    elif align == "right":
        tx = x - xa
    else:
        tx = x
    if valign == "middle":
        ty = y + (ascent - descent) / 2.0 - 0.5
    elif valign == "top":
        ty = y + ascent
    else:
        ty = y
    set_color(ctx, color)
    ctx.move_to(tx, ty)
    ctx.show_text(text)
    ctx.restore()
    return xa


def _resolve_run_font(st):
    if "u" in st:
        return FONT_MATH, False, False
    if "M" in st:
        return FONT_MONO, ("S" in st), False
    if any(c in st for c in ("r", "i", "B", "I")):
        return FONT_SERIF, (("B" in st) or ("I" in st)), (("i" in st) or ("I" in st))
    return FONT_SANS, ("S" in st), ("t" in st)


def measure_runs(ctx, runs, base_size=14):
    total_w = 0.0
    for txt, st in runs:
        scale = 0.74 if ("_" in st or "^" in st) else 1.0
        sz = base_size * scale
        fam, bold, italic = _resolve_run_font(st)
        select_font(ctx, fam, sz, bold, italic)
        _, _, _, _, xa, _ = ctx.text_extents(txt)
        # Add tiny extra advance after italic glyph before subscript/roman so italic overhang never collides
        extra = 0.8 if (italic and len(txt) == 1) else 0.0
        total_w += xa + extra
    return total_w


def draw_runs(ctx, x, y, runs, base_size=14, color="text_dark", align="center", valign="middle"):
    ctx.save()
    select_font(ctx, FONT_SANS, base_size, False, False)
    ascent, descent, _, _, _ = ctx.font_extents()
    w = measure_runs(ctx, runs, base_size)
    if align == "center":
        cx = x - w / 2.0
    elif align == "right":
        cx = x - w
    else:
        cx = x
    if valign == "middle":
        cy = y + (ascent - descent) / 2.0 - 0.5
    elif valign == "top":
        cy = y + ascent
    else:
        cy = y

    set_color(ctx, color)
    for txt, st in runs:
        scale = 0.74 if ("_" in st or "^" in st) else 1.0
        sz = base_size * scale
        dy = 0.0
        if "_" in st:
            dy = base_size * 0.25
        elif "^" in st:
            dy = -base_size * 0.34
        fam, bold, italic = _resolve_run_font(st)
        select_font(ctx, fam, sz, bold, italic)
        ctx.move_to(cx, cy + dy)
        ctx.show_text(txt)
        _, _, _, _, xa, _ = ctx.text_extents(txt)
        extra = 0.8 if (italic and len(txt) == 1) else 0.0
        cx += xa + extra
    ctx.restore()
    return w


def draw_pill(ctx, cx, cy, text, size=11.5, fill="#FFFFFF", stroke="#CBD5E1", color="text_mid", pad_x=7, pad_y=3, mono=False, bold=False):
    ctx.save()
    fam = FONT_MONO if mono else FONT_SANS
    select_font(ctx, fam, size, bold, False)
    _, _, tw, _, xa, _ = ctx.text_extents(text)
    ascent, descent, _, _, _ = ctx.font_extents()
    w = max(tw, xa) + 2 * pad_x
    h = (ascent + descent) + 2 * pad_y - 2
    draw_box(ctx, cx - w / 2.0, cy - h / 2.0, w, h, r=h / 2.0, fill=fill, stroke=stroke, lw=0.95)
    draw_text(ctx, cx, cy, text, size=size, color=color, family=fam, bold=bold, align="center", valign="middle")
    ctx.restore()
    return w, h


def draw_rich_pill(ctx, cx, cy, runs, size=11.0, fill="#FFFFFF", stroke="#CBD5E1", color="text_dark", pad_x=9, pad_y=4):
    ctx.save()
    select_font(ctx, FONT_SANS, size, False, False)
    ascent, descent, _, _, _ = ctx.font_extents()
    tw = measure_runs(ctx, runs, size)
    w = tw + 2 * pad_x
    h = (ascent + descent) + 2 * pad_y - 1
    draw_box(ctx, cx - w / 2.0, cy - h / 2.0, w, h, r=h / 2.0, fill=fill, stroke=stroke, lw=1.0)
    draw_runs(ctx, cx, cy, runs, base_size=size, color=color, align="center", valign="middle")
    ctx.restore()
    return w, h


def draw_arrowhead(ctx, x, y, angle, size=7.2, color="arrow"):
    ctx.save()
    set_color(ctx, color)
    ctx.translate(x, y)
    ctx.rotate(angle)
    ctx.move_to(0, 0)
    ctx.line_to(-size, -size * 0.44)
    ctx.line_to(-size * 0.78, 0)
    ctx.line_to(-size, size * 0.44)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_poly_arrow(ctx, pts, color="arrow", lw=1.45, dash=None, head=True, head_size=7.4, corner_r=5.0):
    """Draw a polyline with rounded 90-degree corners and stealth arrowhead."""
    if len(pts) < 2:
        return
    ctx.save()
    set_color(ctx, color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if dash:
        ctx.set_dash(dash)

    end_x, end_y = pts[-1]
    prev_x, prev_y = pts[-2]
    ang = math.atan2(end_y - prev_y, end_x - prev_x)
    trim = head_size * 0.55 if head else 0.0
    adj_pts = list(pts[:-1]) + [(end_x - trim * math.cos(ang), end_y - trim * math.sin(ang))]

    ctx.move_to(*adj_pts[0])
    for i in range(1, len(adj_pts) - 1):
        p0 = adj_pts[i - 1]
        p1 = adj_pts[i]
        p2 = adj_pts[i + 1]
        v1 = (p0[0] - p1[0], p0[1] - p1[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 > 1e-3 and l2 > 1e-3 and corner_r > 0:
            rc = min(corner_r, l1 * 0.45, l2 * 0.45)
            s1 = (p1[0] + v1[0] / l1 * rc, p1[1] + v1[1] / l1 * rc)
            s2 = (p1[0] + v2[0] / l2 * rc, p1[1] + v2[1] / l2 * rc)
            ctx.line_to(*s1)
            ctx.curve_to(p1[0], p1[1], p1[0], p1[1], s2[0], s2[1])
        else:
            ctx.line_to(*p1)
    ctx.line_to(*adj_pts[-1])
    ctx.stroke()
    ctx.restore()

    if head:
        draw_arrowhead(ctx, end_x, end_y, ang, size=head_size, color=color)


def draw_op_circle(ctx, cx, cy, r=9.5, op="+", fill="#FFFFFF", stroke="#475569", lw=1.2):
    ctx.save()
    ctx.arc(cx, cy, r, 0, 2 * math.pi)
    set_color(ctx, fill)
    ctx.fill_preserve()
    set_color(ctx, stroke)
    ctx.set_line_width(lw)
    ctx.stroke()
    if op == "+":
        d = r * 0.55
        ctx.move_to(cx - d, cy)
        ctx.line_to(cx + d, cy)
        ctx.move_to(cx, cy - d)
        ctx.line_to(cx, cy + d)
        ctx.stroke()
    elif op == "x":
        d = r * 0.42
        ctx.move_to(cx - d, cy - d)
        ctx.line_to(cx + d, cy + d)
        ctx.move_to(cx - d, cy + d)
        ctx.line_to(cx + d, cy - d)
        ctx.stroke()
    ctx.restore()


def draw_panel_shell(ctx, x, y, w, h, letter, title, accent_color="#1E3A8A", title_offset_x=12):
    draw_box(ctx, x, y, w, h, r=8, fill="panel_fill", stroke="panel_stroke", lw=1.15)
    ctx.save()
    rounded_path(ctx, x, y, w, 32, r=8)
    ctx.clip()
    ctx.rectangle(x, y, w, 32)
    set_color(ctx, "#EEF2F6")
    ctx.fill()
    ctx.restore()
    ctx.save()
    set_color(ctx, "panel_stroke")
    ctx.set_line_width(1.0)
    ctx.move_to(x, y + 32)
    ctx.line_to(x + w, y + 32)
    ctx.stroke()
    ctx.restore()

    draw_runs(
        ctx,
        x + title_offset_x,
        y + 16,
        [(f"({letter}) ", "B"), (title, "S")],
        base_size=14.5,
        color=accent_color,
        align="left",
        valign="middle",
    )


def draw_car(ctx, cx, cy, angle, length=24, width=12, fill="#2563EB", stroke="#1E3A8A"):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(angle)
    rounded_path(ctx, -length / 2, -width / 2, length, width, r=3.0)
    set_color(ctx, fill)
    ctx.fill_preserve()
    set_color(ctx, stroke)
    ctx.set_line_width(1.1)
    ctx.stroke()
    rounded_path(ctx, length * 0.04, -width * 0.34, length * 0.24, width * 0.68, r=1.2)
    set_color(ctx, "#FFFFFF", 0.78)
    ctx.fill()
    ctx.restore()


def draw_star(ctx, cx, cy, r_out=7.5, r_in=3.4, fill="#F59E0B", stroke="#B45309"):
    ctx.save()
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        px = cx + r * math.cos(ang)
        py = cy + r * math.sin(ang)
        if i == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.close_path()
    set_color(ctx, fill)
    ctx.fill_preserve()
    set_color(ctx, stroke)
    ctx.set_line_width(1.0)
    ctx.stroke()
    ctx.restore()


def draw_bev_scene(ctx, x, y, w, h):
    """Custom vector Bird's-Eye-View multi-agent driving scene."""
    draw_box(ctx, x, y, w, h, r=6, fill="#F1F5F9", stroke="#CBD5E1", lw=1.0)
    ctx.save()
    rounded_path(ctx, x, y, w, h, r=6)
    ctx.clip()

    set_color(ctx, "#E2E8F0")
    ctx.set_line_width(0.6)
    for gx in range(int(x), int(x + w), 22):
        ctx.move_to(gx, y)
        ctx.line_to(gx, y + h)
    for gy in range(int(y), int(y + h), 22):
        ctx.move_to(x, gy)
        ctx.line_to(x + w, gy)
    ctx.stroke()

    def road_curve_top(ctx):
        ctx.move_to(x - 10, y + h * 0.56)
        ctx.curve_to(x + w * 0.34, y + h * 0.54, x + w * 0.62, y + h * 0.20, x + w + 10, y + h * 0.16)

    ctx.new_path()
    road_curve_top(ctx)
    ctx.line_to(x + w + 10, y + h * 0.68)
    ctx.curve_to(x + w * 0.66, y + h * 0.72, x + w * 0.38, y + h * 1.03, x - 10, y + h * 1.05)
    ctx.close_path()
    set_color(ctx, "#E2E8F0")
    ctx.fill()

    # Road edges (Amber)
    set_color(ctx, "road_stroke")
    ctx.set_line_width(2.2)
    road_curve_top(ctx)
    ctx.stroke()
    ctx.move_to(x - 10, y + h * 1.05)
    ctx.curve_to(x + w * 0.38, y + h * 1.03, x + w * 0.66, y + h * 0.72, x + w + 10, y + h * 0.68)
    ctx.stroke()

    # Polyline nodes along top road edge
    for t_param in (0.14, 0.30, 0.46, 0.62, 0.78, 0.92):
        p0 = (x - 10, y + h * 0.56)
        p1 = (x + w * 0.34, y + h * 0.54)
        p2 = (x + w * 0.62, y + h * 0.20)
        p3 = (x + w + 10, y + h * 0.16)
        u = 1 - t_param
        px = u**3 * p0[0] + 3 * u**2 * t_param * p1[0] + 3 * u * t_param**2 * p2[0] + t_param**3 * p3[0]
        py = u**3 * p0[1] + 3 * u**2 * t_param * p1[1] + 3 * u * t_param**2 * p2[1] + t_param**3 * p3[1]
        ctx.arc(px, py, 2.3, 0, 2 * math.pi)
        set_color(ctx, "#FFFFFF")
        ctx.fill_preserve()
        set_color(ctx, "road_stroke")
        ctx.set_line_width(1.2)
        ctx.stroke()

    # Dashed lane centerline
    ctx.save()
    set_color(ctx, "#64748B")
    ctx.set_line_width(1.3)
    ctx.set_dash([7, 6])
    ctx.move_to(x - 10, y + h * 0.81)
    ctx.curve_to(x + w * 0.36, y + h * 0.79, x + w * 0.64, y + h * 0.46, x + w + 10, y + h * 0.42)
    ctx.stroke()
    ctx.restore()

    # 50m ego perception radius
    ego_x, ego_y = x + w * 0.37, y + h * 0.76
    ego_ang = -0.44
    ctx.save()
    ctx.arc(ego_x, ego_y, 68, 0, 2 * math.pi)
    set_color(ctx, "#3B82F6", 0.08)
    ctx.fill_preserve()
    set_color(ctx, "#2563EB", 0.45)
    ctx.set_line_width(1.1)
    ctx.set_dash([4, 3])
    ctx.stroke()
    ctx.restore()

    # Target trajectory to Goal star g (placed cleanly inside lane with pill below-right in open area!)
    goal_x, goal_y = x + w * 0.87, y + h * 0.31
    ctx.save()
    set_color(ctx, "#2563EB", 0.65)
    ctx.set_line_width(1.4)
    ctx.set_dash([3, 3])
    ctx.move_to(ego_x, ego_y)
    ctx.curve_to(x + w * 0.55, y + h * 0.63, x + w * 0.70, y + h * 0.37, goal_x, goal_y)
    ctx.stroke()
    ctx.restore()
    draw_star(ctx, goal_x, goal_y, r_out=7.5, r_in=3.5)
    # Clean translucent pill above the top road edge with subtle pointer to star
    pill_gx, pill_gy = x + w * 0.80, y + 15
    ctx.save()
    set_color(ctx, "#D97706", 0.75)
    ctx.set_line_width(1.0)
    ctx.move_to(pill_gx + 6, pill_gy + 8)
    ctx.line_to(goal_x - 3, goal_y - 6)
    ctx.stroke()
    ctx.restore()
    draw_rich_pill(
        ctx,
        pill_gx,
        pill_gy,
        [("Goal ", "S"), ("g", "I")],
        size=10.5,
        fill="#FFFBEB",
        stroke="#F59E0B",
        color="road_dark",
        pad_x=6,
        pad_y=2,
    )

    # Partner vehicles
    partners = [
        (x + w * 0.60, y + h * 0.40, -0.48),
        (x + w * 0.16, y + h * 0.70, -0.14),
        (x + w * 0.68, y + h * 0.58, -0.40),
    ]
    for px, py, pang in partners:
        draw_poly_arrow(
            ctx,
            [(px, py), (px + 20 * math.cos(pang), py + 20 * math.sin(pang))],
            color="part_stroke",
            lw=1.3,
            head_size=5.5,
        )
        draw_car(ctx, px, py, pang, length=21, width=10.5, fill="#5EEAD4", stroke="part_dark")

    # Ego local coordinate axes + Ego vehicle
    ax_len = 24
    draw_poly_arrow(
        ctx,
        [(ego_x, ego_y), (ego_x + ax_len * math.cos(ego_ang), ego_y + ax_len * math.sin(ego_ang))],
        color="ego_dark",
        lw=1.5,
        head_size=5.8,
    )
    perp_ang = ego_ang - math.pi / 2
    draw_poly_arrow(
        ctx,
        [(ego_x, ego_y), (ego_x + 17 * math.cos(perp_ang), ego_y + 17 * math.sin(perp_ang))],
        color="ego_dark",
        lw=1.3,
        head_size=5.0,
    )
    draw_car(ctx, ego_x, ego_y, ego_ang, length=23, width=11.5, fill="#3B82F6", stroke="ego_dark")

    # Top-left scene badge & legend
    draw_box(ctx, x + 7, y + 7, 136, 20, r=4, fill="#FFFFFF", stroke="#CBD5E1", lw=0.8, fill_alpha=0.94)
    draw_text(ctx, x + 75, y + 17, "C Vectorized Sim (BEV)", size=11.2, bold=True, color="text_dark", align="center", valign="middle")

    draw_box(ctx, x + 7, y + 30, 108, 44, r=4, fill="#FFFFFF", stroke="#E2E8F0", lw=0.7, fill_alpha=0.90)
    for idx, (lbl, col) in enumerate((("Ego Frame", "ego_stroke"), ("Partners (≤31)", "part_stroke"), ("Road Graph", "road_stroke"))):
        ly = y + 38 + idx * 13
        ctx.arc(x + 15, ly, 3.2, 0, 2 * math.pi)
        set_color(ctx, col)
        ctx.fill()
        draw_text(ctx, x + 23, ly, lbl, size=10.4, color="text_mid", valign="middle")

    ctx.restore()


def draw_sine_wave_icon(ctx, x, y, w, h, color="#4F46E5"):
    ctx.save()
    set_color(ctx, color)
    ctx.set_line_width(1.35)
    steps = 28
    for k in range(steps + 1):
        px = x + w * (k / steps)
        py = y + h / 2.0 - (h * 0.38) * math.sin(2 * math.pi * (k / steps))
        if k == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.stroke()
    ctx.restore()


def render_figure(ctx):
    ctx.rectangle(0, 0, WIDTH, HEIGHT)
    set_color(ctx, "bg")
    ctx.fill()

    # =========================================================================
    # PANEL GEOMETRIES
    # =========================================================================
    top_y = 14
    top_h = 526
    # (a) Simulation & Window: x=16..290 (w=274)
    pa_x, pa_w = 16, 274
    # (b) Set-Based Spatial Encoder: x=308..616 (w=308)
    pb_x, pb_w = 308, 308
    # (c) Windowed Sparse MoE-Transformer: x=634..1164 (w=530)
    pc_x, pc_w = 634, 530
    # (d) Readout & Actor-Critic Heads: x=1182..1424 (w=242)
    pd_x, pd_w = 1182, 242

    # (e) Bottom Closed-Loop System Bar: x=16..1424, y=580..742 (h=162)
    # Note: 40px clean middle corridor y=540..580 for zero-overlap closed-loop buses!
    pe_x, pe_y, pe_w, pe_h = 16, 580, 1408, 162

    draw_panel_shell(ctx, pa_x, top_y, pa_w, top_h, "a", "Sim & Window Buffer", "ego_dark")
    draw_panel_shell(ctx, pb_x, top_y, pb_w, top_h, "b", "Set-Based Spatial Encoder", "text_dark")
    draw_panel_shell(ctx, pc_x, top_y, pc_w, top_h, "c", "Windowed Sparse MoE-Transformer", "moe_dark")
    draw_panel_shell(ctx, pd_x, top_y, pd_w, top_h, "d", "Readout & Heads", "head_dark")
    # Offset (e) title to x + 104 so left I/O vertical channels (x=46, x=84) never cross header text!
    draw_panel_shell(
        ctx,
        pe_x,
        pe_y,
        pe_w,
        pe_h,
        "e",
        "Closed-Loop Chunked Sequence PPO Training & Four-Stage Benchmark Suite",
        "text_dark",
        title_offset_x=104,
    )

    # =========================================================================
    # PANEL (a): BEV DRIVING SCENE + SLIDING OBSERVATION WINDOW
    # =========================================================================
    bev_x, bev_y, bev_w, bev_h = pa_x + 12, top_y + 42, pa_w - 24, 164
    draw_bev_scene(ctx, bev_x, bev_y, bev_w, bev_h)

    draw_poly_arrow(
        ctx,
        [(pa_x + pa_w / 2, bev_y + bev_h), (pa_x + pa_w / 2, bev_y + bev_h + 28)],
        color="ego_dark",
        lw=1.5,
    )
    draw_pill(
        ctx,
        pa_x + pa_w / 2 + 56,
        bev_y + bev_h + 14,
        "Ego-Frame Obs",
        size=10.6,
        fill="#EFF6FF",
        stroke="#BFDBFE",
        color="ego_dark",
    )

    win_x, win_y, win_w, win_h = pa_x + 12, bev_y + bev_h + 30, pa_w - 24, 278
    draw_box(ctx, win_x, win_y, win_w, win_h, r=6, fill="#FFFFFF", stroke="#94A3B8", lw=1.1, shadow=True)
    draw_runs(
        ctx,
        win_x + win_w / 2,
        win_y + 16,
        [("Sliding Window ", "S"), ("(N = 8)", "B")],
        base_size=13.5,
        color="text_dark",
    )

    cards_y = win_y + 32
    card_labels = [
        ("t−N+1", "#F1F5F9", "#94A3B8"),
        ("···", "#F1F5F9", "#94A3B8"),
        ("t−1", "#E0F2FE", "#60A5FA"),
        ("t", "#DBEAFE", "#2563EB"),
    ]
    cw, ch = 51, 42
    gap_c = 6
    start_cx = win_x + (win_w - (4 * cw + 3 * gap_c)) / 2
    for idx, (tlbl, cfill, cstr) in enumerate(card_labels):
        cx = start_cx + idx * (cw + gap_c)
        is_cur = idx == 3
        draw_box(ctx, cx, cards_y, cw, ch, r=4, fill=cfill, stroke=cstr, lw=1.5 if is_cur else 1.0)
        if tlbl == "···":
            draw_text(ctx, cx + cw / 2, cards_y + ch / 2, "···", size=14, bold=True, color="text_muted", align="center", valign="middle")
        else:
            draw_runs(
                ctx,
                cx + cw / 2,
                cards_y + 14,
                [("o", "I"), (tlbl, "r_")],
                base_size=12.8,
                color="ego_dark" if is_cur else "text_mid",
            )
            draw_text(
                ctx,
                cx + cw / 2,
                cards_y + 31,
                "current" if is_cur else "history",
                size=9.6,
                color="ego_stroke" if is_cur else "text_muted",
                align="center",
                valign="middle",
            )

    draw_box(ctx, win_x + 10, cards_y + 49, win_w - 20, 24, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.8, dash=[3, 2])
    draw_runs(
        ctx,
        win_x + win_w / 2,
        cards_y + 61,
        [("Reset / Respawn: left-pad ", "s"), ("o", "I"), ("init", "r_")],
        base_size=11.0,
        color="text_mid",
    )

    draw_runs(
        ctx,
        win_x + win_w / 2,
        cards_y + 88,
        [("Each Frame ", "s"), ("o", "I"), ("k", "i_"), (" ∈ ℝ", "u"), ("1121", "r^"), ("  (B · N tokens)", "s")],
        base_size=11.8,
        color="text_dark",
    )

    mod_specs = [
        ("Ego State", "8 / 11-d", "ego_fill", "ego_stroke", "ego_dark", win_y + 142),
        ("Partner Entities", "31 × 7 (217-d)", "part_fill", "part_stroke", "part_dark", win_y + 186),
        ("Road Polylines", "128 × 7 (896-d)", "road_fill", "road_stroke", "road_dark", win_y + 230),
    ]
    mod_centers_y = []
    for mtitle, mdim, mfill, mstr, mdark, my in mod_specs:
        mh = 36
        draw_box(ctx, win_x + 10, my, win_w - 20, mh, r=5, fill=mfill, stroke=mstr, lw=1.2)
        draw_text(ctx, win_x + 18, my + mh / 2, mtitle, size=12.2, bold=True, color=mdark, valign="middle")
        draw_pill(ctx, win_x + win_w - 64, my + mh / 2, mdim, size=10.2, fill="#FFFFFF", stroke=mstr, color=mdark, mono=True)
        mod_centers_y.append(my + mh / 2)

    # =========================================================================
    # PANEL (b): SET-BASED SPATIAL ENCODER (With dedicated right routing lane!)
    # =========================================================================
    draw_pill(
        ctx,
        pb_x + pb_w / 2,
        top_y + 49,
        "Shared Weights Across All B · N Frames",
        size=11.0,
        fill="#FFFFFF",
        stroke="#CBD5E1",
        color="text_mid",
    )

    br_x = pb_x + 14
    # Leave 24px clean routing gutter on the right of the 3 branch cards so NO lines ever cross boxes!
    br_card_w = pb_w - 48  # 260 px
    br_full_w = pb_w - 26  # 282 px (for Fusion & Token boxes below)

    # Branch 1: Ego Encoder (y: top_y + 68..124)
    b1_y, b1_h = top_y + 68, 56
    draw_box(ctx, br_x, b1_y, br_card_w, b1_h, r=6, fill="ego_fill", stroke="ego_stroke", lw=1.2, shadow=True)
    draw_text(ctx, br_x + 10, b1_y + 17, "Ego MLP Encoder", size=12.5, bold=True, color="ego_dark", valign="middle")
    draw_pill(ctx, br_x + br_card_w - 42, b1_y + 17, "B·N × 64", size=9.8, fill="#FFFFFF", stroke="ego_stroke", color="ego_dark", mono=True)
    draw_text(ctx, br_x + 10, b1_y + 39, "Linear(8→64) · LayerNorm · Linear(64)", size=10.8, color="text_mid", valign="middle")

    # Branch 2: Partner PointNet Encoder (y: top_y + 136..208)
    b2_y, b2_h = top_y + 136, 72
    draw_box(ctx, br_x, b2_y, br_card_w, b2_h, r=6, fill="part_fill", stroke="part_stroke", lw=1.2, shadow=True)
    draw_text(ctx, br_x + 10, b2_y + 17, "Partner PointNet Encoder", size=12.5, bold=True, color="part_dark", valign="middle")
    draw_pill(ctx, br_x + br_card_w - 42, b2_y + 17, "B·N × 64", size=9.8, fill="#FFFFFF", stroke="part_stroke", color="part_dark", mono=True)
    draw_box(ctx, br_x + 8, b2_y + 33, 146, 27, r=4, fill="#FFFFFF", stroke="part_stroke", lw=0.9)
    draw_text(ctx, br_x + 81, b2_y + 46.5, "MLP (7→64) + LN", size=10.5, color="text_dark", align="center", valign="middle")
    draw_poly_arrow(ctx, [(br_x + 154, b2_y + 46.5), (br_x + 167, b2_y + 46.5)], color="part_dark", lw=1.2, head_size=5.2)
    draw_box(ctx, br_x + 167, b2_y + 33, 85, 27, r=4, fill="#CCFBF1", stroke="part_dark", lw=1.0)
    draw_text(ctx, br_x + 209.5, b2_y + 46.5, "MaxPool(31)", size=10.3, bold=True, color="part_dark", align="center", valign="middle")

    # Branch 3: Road Graph PointNet Encoder (y: top_y + 220..304)
    b3_y, b3_h = top_y + 220, 84
    draw_box(ctx, br_x, b3_y, br_card_w, b3_h, r=6, fill="road_fill", stroke="road_stroke", lw=1.2, shadow=True)
    draw_text(ctx, br_x + 10, b3_y + 17, "Road Graph PointNet", size=12.5, bold=True, color="road_dark", valign="middle")
    draw_pill(ctx, br_x + br_card_w - 42, b3_y + 17, "B·N × 64", size=9.8, fill="#FFFFFF", stroke="road_stroke", color="road_dark", mono=True)
    draw_text(ctx, br_x + 10, b3_y + 36, "7-Class Road Type One-Hot (7 → 13-d)", size=10.5, color="road_dark", valign="middle")
    draw_box(ctx, br_x + 8, b3_y + 49, 146, 27, r=4, fill="#FFFFFF", stroke="road_stroke", lw=0.9)
    draw_text(ctx, br_x + 81, b3_y + 62.5, "MLP (13→64) + LN", size=10.5, color="text_dark", align="center", valign="middle")
    draw_poly_arrow(ctx, [(br_x + 154, b3_y + 62.5), (br_x + 167, b3_y + 62.5)], color="road_dark", lw=1.2, head_size=5.2)
    draw_box(ctx, br_x + 167, b3_y + 49, 85, 27, r=4, fill="#FEF3C7", stroke="road_dark", lw=1.0)
    draw_text(ctx, br_x + 209.5, b3_y + 62.5, "MaxPool(128)", size=10.2, bold=True, color="road_dark", align="center", valign="middle")

    # Input routing from Panel (a) 3 modalities to Panel (b) 3 branches
    mod_right_x = win_x + win_w - 10
    bus_x1 = pa_x + pa_w + 4
    bus_x2 = pa_x + pa_w + 10
    bus_x3 = pa_x + pa_w + 16
    draw_poly_arrow(
        ctx,
        [(mod_right_x, mod_centers_y[0]), (bus_x1, mod_centers_y[0]), (bus_x1, b1_y + b1_h / 2), (br_x, b1_y + b1_h / 2)],
        color="ego_stroke",
        lw=1.4,
    )
    draw_poly_arrow(
        ctx,
        [(mod_right_x, mod_centers_y[1]), (bus_x2, mod_centers_y[1]), (bus_x2, b2_y + b2_h / 2), (br_x, b2_y + b2_h / 2)],
        color="part_stroke",
        lw=1.4,
    )
    draw_poly_arrow(
        ctx,
        [(mod_right_x, mod_centers_y[2]), (bus_x3, mod_centers_y[2]), (bus_x3, b3_y + b3_h / 2), (br_x, b3_y + b3_h / 2)],
        color="road_stroke",
        lw=1.4,
    )

    # Shared Modality Fusion Block (y: top_y + 324..392)
    fus_y, fus_h = top_y + 324, 68
    # Clean non-overlapping right-gutter collector wires from B1, B2, B3 into top-right of Fusion!
    rx_b1 = br_x + br_card_w + 18
    rx_b2 = br_x + br_card_w + 11
    rx_b3 = br_x + br_card_w + 4
    draw_poly_arrow(
        ctx,
        [(br_x + br_card_w, b1_y + b1_h / 2), (rx_b1, b1_y + b1_h / 2), (rx_b1, fus_y)],
        color="ego_stroke",
        lw=1.3,
        head_size=5.6,
    )
    draw_poly_arrow(
        ctx,
        [(br_x + br_card_w, b2_y + b2_h / 2), (rx_b2, b2_y + b2_h / 2), (rx_b2, fus_y)],
        color="part_stroke",
        lw=1.3,
        head_size=5.6,
    )
    draw_poly_arrow(
        ctx,
        [(br_x + br_card_w, b3_y + b3_h / 2), (rx_b3, b3_y + b3_h / 2), (rx_b3, fus_y)],
        color="road_stroke",
        lw=1.3,
        head_size=5.6,
    )

    draw_box(ctx, br_x, fus_y, br_full_w, fus_h, r=6, fill="#FFFFFF", stroke="enc_stroke", lw=1.25, shadow=True)
    draw_text(ctx, br_x + 12, fus_y + 18, "Shared Modality Fusion", size=12.6, bold=True, color="text_dark", valign="middle")
    draw_pill(ctx, br_x + br_full_w - 48, fus_y + 18, "B × N × 256", size=10.0, fill="#F1F5F9", stroke="enc_stroke", color="text_dark", mono=True)
    draw_text(ctx, br_x + 12, fus_y + 39, "Concat(192) → GELU → Linear(192→256)", size=11.1, color="text_mid", valign="middle")
    draw_text(ctx, br_x + 12, fus_y + 56, "→ ReLU → Reshape [B, N, 256]", size=11.0, color="attn_dark", bold=True, valign="middle")

    # Sinusoidal Positional Encoding addition
    pe_add_y = top_y + 422
    mid_bx = pb_x + pb_w * 0.68
    draw_poly_arrow(ctx, [(mid_bx, fus_y + fus_h), (mid_bx, pe_add_y - 10)], color="enc_stroke", lw=1.4, head_size=6.0)
    draw_op_circle(ctx, mid_bx, pe_add_y, r=10, op="+", fill="#EEF2FF", stroke="attn_stroke", lw=1.3)

    pos_w = 156
    draw_box(ctx, br_x, pe_add_y - 20, pos_w, 40, r=5, fill="attn_fill", stroke="attn_stroke", lw=1.1)
    draw_sine_wave_icon(ctx, br_x + 8, pe_add_y - 13, 24, 26, color="attn_stroke")
    draw_text(ctx, br_x + 37, pe_add_y - 7, "Sinusoidal PE", size=11.4, bold=True, color="attn_dark", valign="middle")
    draw_runs(ctx, br_x + 37, pe_add_y + 10, [("P", "B"), ("0..N−1", "r_"), (" ∈ ℝ", "u"), ("N×256", "r^")], base_size=10.6, color="text_mid", align="left")
    draw_poly_arrow(ctx, [(br_x + pos_w, pe_add_y), (mid_bx - 10, pe_add_y)], color="attn_stroke", lw=1.3, head_size=5.6)

    # Token Sequence Output Box X^(0)
    tok0_y, tok0_h = top_y + 454, 56
    draw_poly_arrow(ctx, [(mid_bx, pe_add_y + 10), (mid_bx, tok0_y)], color="attn_stroke", lw=1.4, head_size=6.0)
    draw_box(ctx, br_x, tok0_y, br_full_w, tok0_h, r=6, fill="#EEF2FF", stroke="attn_stroke", lw=1.3)
    draw_runs(
        ctx,
        br_x + br_full_w / 2,
        tok0_y + 17,
        [("Spatio-Temporal Tokens  ", "S"), ("X", "B"), ("(0)", "r^"), (" ∈ ℝ", "u"), ("B×N×256", "r^")],
        base_size=12.0,
        color="attn_dark",
    )
    slot_w, slot_gap, n_show = 27, 4, 7
    sx0 = br_x + (br_full_w - (n_show * slot_w + (n_show - 1) * slot_gap)) / 2
    for si, sl in enumerate(("0", "1", "2", "···", "N−3", "N−2", "N−1")):
        is_last = si == n_show - 1
        draw_box(
            ctx,
            sx0 + si * (slot_w + slot_gap),
            tok0_y + 30,
            slot_w,
            19,
            r=3,
            fill="#DBEAFE" if is_last else "#FFFFFF",
            stroke="#2563EB" if is_last else "#818CF8",
            lw=1.2 if is_last else 0.8,
        )
        draw_text(
            ctx,
            sx0 + si * (slot_w + slot_gap) + slot_w / 2,
            tok0_y + 39.5,
            sl,
            size=9.5,
            bold=is_last,
            color="ego_dark" if is_last else "text_mid",
            align="center",
            valign="middle",
        )

    # =========================================================================
    # PANEL (c): LEFT TOWER (Pre-LN Layer x L) + RIGHT CALLOUT (Top1MoE)
    # =========================================================================
    tw_x, tw_y, tw_w, tw_h = pc_x + 12, top_y + 44, 198, 466
    draw_box(ctx, tw_x, tw_y, tw_w, tw_h, r=7, fill="#FFFFFF", stroke="#94A3B8", lw=1.2, dash=[5, 3])
    draw_pill(
        ctx,
        tw_x + tw_w / 2,
        tw_y + 15,
        "Pre-LN Layer (× L, L=1)",
        size=10.8,
        fill="#F1F5F9",
        stroke="#64748B",
        color="text_dark",
        bold=True,
    )

    tower_cx = tw_x + tw_w * 0.54
    res_lane_x = tw_x + 15
    blk_x = tw_x + 27
    blk_w = tw_w - 36

    in_y = tok0_y + tok0_h / 2
    draw_poly_arrow(
        ctx,
        [(br_x + br_full_w, in_y), (tower_cx, in_y), (tower_cx, tw_y + 428)],
        color="attn_stroke",
        lw=1.5,
        head_size=6.4,
    )

    ln1_y, ln1_h = tw_y + 396, 28
    draw_box(ctx, blk_x, ln1_y, blk_w, ln1_h, r=4, fill="#F8FAFC", stroke="#64748B", lw=1.0)
    draw_text(ctx, blk_x + blk_w / 2, ln1_y + ln1_h / 2, "Pre-LayerNorm (256)", size=11.3, bold=True, color="text_dark", align="center", valign="middle")

    mhsa_y, mhsa_h = tw_y + 310, 72
    draw_poly_arrow(ctx, [(tower_cx, ln1_y), (tower_cx, mhsa_y + mhsa_h)], color="attn_stroke", lw=1.35, head_size=5.8)
    draw_box(ctx, blk_x, mhsa_y, blk_w, mhsa_h, r=6, fill="attn_fill", stroke="attn_stroke", lw=1.3, shadow=True)
    draw_text(ctx, blk_x + blk_w / 2, mhsa_y + 18, "Bidirectional MHSA", size=12.4, bold=True, color="attn_dark", align="center", valign="middle")
    draw_runs(
        ctx,
        blk_x + blk_w / 2,
        mhsa_y + 37,
        [("H", "i"), (" = 4 heads,  ", "s"), ("d", "i"), ("k", "i_"), (" = 64", "s")],
        base_size=11.0,
        color="text_mid",
    )
    draw_text(ctx, blk_x + blk_w / 2, mhsa_y + 55, "Full Past Window (No Mask)", size=10.3, color="attn_stroke", bold=True, align="center", valign="middle")

    add1_y = tw_y + 282
    draw_poly_arrow(ctx, [(tower_cx, mhsa_y), (tower_cx, add1_y + 10)], color="attn_stroke", lw=1.35, head_size=5.8)
    draw_op_circle(ctx, tower_cx, add1_y, r=9.5, op="+", fill="#FFFFFF", stroke="attn_stroke", lw=1.3)
    split1_y = tw_y + 436
    ctx.save()
    ctx.arc(tower_cx, split1_y, 2.8, 0, 2 * math.pi)
    set_color(ctx, "attn_stroke")
    ctx.fill()
    ctx.restore()
    draw_poly_arrow(
        ctx,
        [(tower_cx, split1_y), (res_lane_x, split1_y), (res_lane_x, add1_y), (tower_cx - 10, add1_y)],
        color="attn_stroke",
        lw=1.15,
        head_size=5.5,
    )

    ln2_y, ln2_h = tw_y + 226, 28
    draw_poly_arrow(ctx, [(tower_cx, add1_y - 10), (tower_cx, ln2_y + ln2_h)], color="moe_stroke", lw=1.35, head_size=5.8)
    draw_box(ctx, blk_x, ln2_y, blk_w, ln2_h, r=4, fill="#F8FAFC", stroke="#64748B", lw=1.0)
    draw_text(ctx, blk_x + blk_w / 2, ln2_y + ln2_h / 2, "Pre-LayerNorm (256)", size=11.3, bold=True, color="text_dark", align="center", valign="middle")

    moe_blk_y, moe_blk_h = tw_y + 132, 78
    draw_poly_arrow(ctx, [(tower_cx, ln2_y), (tower_cx, moe_blk_y + moe_blk_h)], color="moe_stroke", lw=1.35, head_size=5.8)
    draw_box(ctx, blk_x, moe_blk_y, blk_w, moe_blk_h, r=6, fill="moe_fill", stroke="moe_stroke", lw=1.6, shadow=True)
    draw_text(ctx, blk_x + blk_w / 2, moe_blk_y + 20, "Sparse Top-1 MoE", size=12.8, bold=True, color="moe_dark", align="center", valign="middle")
    draw_text(ctx, blk_x + blk_w / 2, moe_blk_y + 40, "Token-wise FFN Routing", size=11.0, color="moe_dark", align="center", valign="middle")
    draw_pill(ctx, blk_x + blk_w / 2, moe_blk_y + 60, "E = 4, Top-k = 1", size=10.0, fill="#FFFFFF", stroke="moe_stroke", color="moe_dark", bold=True)

    add2_y = tw_y + 98
    draw_poly_arrow(ctx, [(tower_cx, moe_blk_y), (tower_cx, add2_y + 10)], color="moe_stroke", lw=1.35, head_size=5.8)
    draw_op_circle(ctx, tower_cx, add2_y, r=9.5, op="+", fill="#FFFFFF", stroke="moe_stroke", lw=1.3)
    split2_y = tw_y + 264
    ctx.save()
    ctx.arc(tower_cx, split2_y, 2.8, 0, 2 * math.pi)
    set_color(ctx, "moe_stroke")
    ctx.fill()
    ctx.restore()
    draw_poly_arrow(
        ctx,
        [(tower_cx, split2_y), (res_lane_x, split2_y), (res_lane_x, add2_y), (tower_cx - 10, add2_y)],
        color="moe_stroke",
        lw=1.15,
        head_size=5.5,
    )

    out_tok_y, out_tok_h = tw_y + 34, 42
    draw_poly_arrow(ctx, [(tower_cx, add2_y - 10), (tower_cx, out_tok_y + out_tok_h)], color="head_stroke", lw=1.4, head_size=5.8)
    draw_box(ctx, blk_x, out_tok_y, blk_w, out_tok_h, r=5, fill="head_fill", stroke="head_stroke", lw=1.25)
    draw_runs(
        ctx,
        blk_x + blk_w / 2,
        out_tok_y + out_tok_h / 2,
        [("Output ", "S"), ("X", "B"), ("(L)", "r^"), (" ∈ ℝ", "u"), ("B×N×256", "r^")],
        base_size=11.5,
        color="head_dark",
    )

    # -------------------------------------------------------------------------
    # RIGHT SUB-PANEL OF (c): ZOOM-IN CALLOUT FOR TOP-1 SPARSE MoE (Top1MoE)
    # -------------------------------------------------------------------------
    zm_x, zm_y, zm_w, zm_h = tw_x + tw_w + 20, top_y + 62, 288, 448
    ctx.save()
    ctx.move_to(blk_x + blk_w, moe_blk_y)
    ctx.line_to(zm_x, zm_y + 8)
    ctx.line_to(zm_x, zm_y + zm_h - 8)
    ctx.line_to(blk_x + blk_w, moe_blk_y + moe_blk_h)
    ctx.close_path()
    set_color(ctx, "#FFE4E6", 0.35)
    ctx.fill()
    set_color(ctx, "moe_stroke", 0.65)
    ctx.set_line_width(1.1)
    ctx.set_dash([4, 3])
    ctx.move_to(blk_x + blk_w, moe_blk_y)
    ctx.line_to(zm_x, zm_y + 8)
    ctx.move_to(blk_x + blk_w, moe_blk_y + moe_blk_h)
    ctx.line_to(zm_x, zm_y + zm_h - 8)
    ctx.stroke()
    ctx.restore()

    draw_box(ctx, zm_x, zm_y, zm_w, zm_h, r=8, fill="moe_bg", stroke="moe_stroke", lw=1.45, shadow=True)
    draw_box(ctx, zm_x + 10, zm_y + 8, zm_w - 20, 26, r=5, fill="moe_fill", stroke="moe_stroke", lw=1.0)
    draw_text(
        ctx,
        zm_x + zm_w / 2,
        zm_y + 21,
        "Token-Level Top-1 Sparse MoE (Top1MoE)",
        size=12.2,
        bold=True,
        color="moe_dark",
        align="center",
        valign="middle",
    )

    zcx = zm_x + zm_w / 2

    # Step 1 inside MoE Zoom: Flattened Spatio-Temporal Tokens
    zt1_y, zt1_h = zm_y + 42, 46
    draw_box(ctx, zm_x + 12, zt1_y, zm_w - 24, zt1_h, r=5, fill="#FFFFFF", stroke="#CBD5E1", lw=1.0)
    draw_runs(
        ctx,
        zcx,
        zt1_y + 13,
        [("Flatten Tokens  ", "S"), ("U", "B"), (" ∈ ℝ", "u"), ("(B·N)×256", "r^"), ("  (agent × frame)", "s")],
        base_size=11.0,
        color="text_dark",
    )
    tok_cols = [
        ("#FFE4E6", "#E11D48"),
        ("#FEF3C7", "#D97706"),
        ("#FFE4E6", "#E11D48"),
        ("#E0E7FF", "#4F46E5"),
        ("#FEF3C7", "#D97706"),
        ("#FFE4E6", "#E11D48"),
    ]
    tc_w, tc_gap = 35, 5
    tc_x0 = zcx - (6 * tc_w + 5 * tc_gap) / 2
    for ti, (tfill, tstr) in enumerate(tok_cols):
        tx = tc_x0 + ti * (tc_w + tc_gap)
        draw_box(ctx, tx, zt1_y + 24, tc_w, 17, r=3, fill=tfill, stroke=tstr, lw=0.9)
        draw_runs(ctx, tx + tc_w / 2, zt1_y + 32.5, [("u", "i"), (f"{ti+1}", "r_")], base_size=10.2, color="text_dark")

    # Step 2 inside MoE Zoom: Bias-Free Linear Router
    rtr_y, rtr_h = zm_y + 102, 66
    draw_poly_arrow(ctx, [(zcx, zt1_y + zt1_h), (zcx, rtr_y)], color="moe_stroke", lw=1.35, head_size=5.6)
    draw_box(ctx, zm_x + 12, rtr_y, zm_w - 24, rtr_h, r=6, fill="#FFFFFF", stroke="moe_stroke", lw=1.25)
    draw_runs(
        ctx,
        zcx,
        rtr_y + 15,
        [("Linear Router  ", "S"), ("W", "B"), ("r", "i_"), (" ∈ ℝ", "u"), ("E×256", "r^"), (" (bias=False, FP32)", "s")],
        base_size=11.0,
        color="moe_dark",
    )
    draw_runs(
        ctx,
        zcx,
        rtr_y + 35,
        [("p", "i"), ("i", "i_"), (" = Softmax(", "r"), ("W", "B"), ("r", "i_"), ("u", "B"), ("i", "i_"), ("),   ", "r"),
         ("e", "i"), ("i", "i_"), ("*", "r^"), (" = argmax ", "r"), ("p", "i"), ("i,e", "i_")],
        base_size=11.4,
        color="text_dark",
    )
    draw_runs(
        ctx,
        zcx,
        rtr_y + 53,
        [("Gate ", "S"), ("g", "I"), ("i", "i_"), (" = max", "r"), ("e ", "i_"), ("p", "i"), ("i,e", "i_"), ("  +  Log ", "s"), ("token_counts", "M")],
        base_size=10.6,
        color="text_mid",
    )

    # Step 3 inside MoE Zoom: Clean Orthogonal Dispatch Manifold (NO crossing over pill!)
    pill_cy = zm_y + 188
    draw_poly_arrow(ctx, [(zcx, rtr_y + rtr_h), (zcx, pill_cy - 10)], color="moe_stroke", lw=1.3, head=False)
    _, pill_h = draw_pill(
        ctx,
        zcx,
        pill_cy,
        "Unpadded Dispatch (argsort · split)",
        size=10.2,
        fill="#FFF1F2",
        stroke="moe_stroke",
        color="moe_dark",
        bold=True,
    )

    exp_y, exp_h = zm_y + 220, 106
    manifold_y = zm_y + 207
    # Stem from bottom of pill down to horizontal manifold bar
    draw_poly_arrow(ctx, [(zcx, pill_cy + pill_h / 2), (zcx, manifold_y)], color="moe_stroke", lw=1.3, head=False)

    exp_w = 55
    exp_gap = 6.5
    exp_x0 = zm_x + 9  # leave generous right lane for Gate g_i wire & pill!
    exp_configs = [
        ("Expert 1", "3 tok", True, "#FFF1F2", "#E11D48", "#881337"),
        ("Expert 2", "2 tok", True, "#FFFBEB", "#D97706", "#92400E"),
        ("Expert 3", "0 tok", False, "#F8FAFC", "#94A3B8", "#64748B"),
        ("Expert 4", "1 tok", True, "#EEF2FF", "#4F46E5", "#312E81"),
    ]
    exp_centers_x = []
    for ei, (ename, ecnt, eact, efill, estr, edark) in enumerate(exp_configs):
        ex = exp_x0 + ei * (exp_w + exp_gap)
        ecx = ex + exp_w / 2
        exp_centers_x.append((ecx, eact, estr))
        draw_poly_arrow(
            ctx,
            [(zcx, manifold_y), (ecx, manifold_y), (ecx, exp_y)],
            color=estr,
            lw=1.3 if eact else 0.95,
            dash=None if eact else [3, 3],
            head_size=5.2,
            corner_r=3.5,
        )
        draw_box(
            ctx,
            ex,
            exp_y,
            exp_w,
            exp_h,
            r=5,
            fill=efill,
            stroke=estr,
            lw=1.35 if eact else 1.0,
            dash=None if eact else [4, 3],
        )
        draw_text(ctx, ecx, exp_y + 15, ename, size=10.8, bold=True, color=edark, align="center", valign="middle")
        draw_pill(ctx, ecx, exp_y + 32, ecnt, size=9.4, fill="#FFFFFF", stroke=estr, color=edark, mono=True)
        if eact:
            draw_text(ctx, ecx, exp_y + 53, "256→512", size=9.6, color="text_dark", align="center", valign="middle")
            draw_text(ctx, ecx, exp_y + 69, "GELU", size=9.8, bold=True, color=edark, align="center", valign="middle")
            draw_text(ctx, ecx, exp_y + 85, "512→256", size=9.6, color="text_dark", align="center", valign="middle")
        else:
            draw_text(ctx, ecx, exp_y + 62, "Skipped", size=10.0, italic=True, color="text_muted", align="center", valign="middle")
            draw_text(ctx, ecx, exp_y + 80, "(0 FLOPs)", size=9.3, color="text_muted", align="center", valign="middle")

    # Step 4 inside MoE Zoom: Gate Multiplication (x) & Scatter Restore
    merge_cx = exp_x0 + (4 * exp_w + 3 * exp_gap) / 2
    gate_op_y = zm_y + 356
    for ecx, eact, estr in exp_centers_x:
        if eact:
            draw_poly_arrow(
                ctx,
                [(ecx, exp_y + exp_h), (ecx, gate_op_y - 15), (merge_cx, gate_op_y - 15), (merge_cx, gate_op_y - 10)],
                color=estr,
                lw=1.15,
                head=False,
                corner_r=3.5,
            )
    draw_arrowhead(ctx, merge_cx, gate_op_y - 10, math.pi / 2, size=5.6, color="moe_stroke")
    draw_op_circle(ctx, merge_cx, gate_op_y, r=10.0, op="x", fill="#FFF1F2", stroke="moe_stroke", lw=1.35)

    # Gate bypass wire in dedicated right lane
    gate_lane_x = zm_x + zm_w - 9
    draw_poly_arrow(
        ctx,
        [(zm_x + zm_w - 12, rtr_y + 50), (gate_lane_x, rtr_y + 50), (gate_lane_x, gate_op_y), (merge_cx + 10, gate_op_y)],
        color="moe_stroke",
        lw=1.3,
        head_size=5.6,
    )
    # Place gate pill cleanly centered on the horizontal wire segment with visible wire on both sides
    draw_rich_pill(
        ctx,
        (merge_cx + 16 + gate_lane_x) / 2,
        gate_op_y,
        [("gate ", "s"), ("g", "I"), ("i", "i_")],
        size=9.6,
        fill="#FFFFFF",
        stroke="moe_stroke",
        color="moe_dark",
        pad_x=5,
        pad_y=1.5,
    )

    zout_y, zout_h = zm_y + 384, 52
    draw_poly_arrow(ctx, [(merge_cx, gate_op_y + 10), (merge_cx, zout_y)], color="moe_stroke", lw=1.35, head_size=5.6)
    draw_box(ctx, zm_x + 12, zout_y, zm_w - 24, zout_h, r=5, fill="#FFFFFF", stroke="moe_stroke", lw=1.15)
    draw_runs(
        ctx,
        zcx,
        zout_y + 17,
        [("Scatter Restore:  ", "S"), ("y", "B"), ("i", "i_"), (" = ", "r"), ("g", "I"), ("i", "i_"), (" · Expert", "r"), ("e*", "i_"), ("(", "r"), ("u", "B"), ("i", "i_"), (")", "r")],
        base_size=11.3,
        color="moe_dark",
    )
    draw_runs(
        ctx,
        zcx,
        zout_y + 37,
        [("Direct PPO gradient via ", "s"), ("g", "I"), ("i", "i_"), ("  (no token drop)", "s")],
        base_size=10.5,
        color="text_mid",
    )

    # =========================================================================
    # PANEL (d): FINAL LN, LAST-FRAME READOUT, TANH & ACTOR-CRITIC HEADS
    # =========================================================================
    dx = pd_x + 12
    dw = pd_w - 24
    dcx = pd_x + pd_w / 2

    # Single smooth connector from Output X^(L) -> above Zoom box -> TOP CENTER of Current-Step Readout
    ro_y, ro_h = top_y + 62, 146
    above_zm_y = top_y + 47
    draw_poly_arrow(
        ctx,
        [
            (blk_x + blk_w, out_tok_y + 15),
            (tw_x + tw_w + 8, out_tok_y + 15),
            (tw_x + tw_w + 8, above_zm_y),
            (dcx, above_zm_y),
            (dcx, ro_y),
        ],
        color="head_stroke",
        lw=1.5,
        head_size=6.2,
    )

    draw_box(ctx, dx, ro_y, dw, ro_h, r=6, fill="#FFFFFF", stroke="head_stroke", lw=1.25, shadow=True)
    draw_text(ctx, dcx, ro_y + 18, "Current-Step Readout", size=12.8, bold=True, color="head_dark", align="center", valign="middle")

    draw_box(ctx, dx + 10, ro_y + 33, dw - 20, 25, r=4, fill="#F8FAFC", stroke="#94A3B8", lw=0.9)
    draw_text(ctx, dcx, ro_y + 45.5, "Final LayerNorm (256)", size=11.0, bold=True, color="text_dark", align="center", valign="middle")

    sel_y = ro_y + 66
    draw_runs(ctx, dx + 12, sel_y + 10, [("Select Frame ", "s"), ("t", "i"), (" :", "s")], base_size=10.6, color="text_mid", align="left")
    ms_w, ms_gap = 21, 3
    ms_x0 = dx + 104
    for mi, ml in enumerate(("0", "···", "N−2", "N−1")):
        is_sel = mi == 3
        w_cur = ms_w + (6 if is_sel else 0)
        draw_box(
            ctx,
            ms_x0 + mi * (ms_w + ms_gap),
            sel_y,
            w_cur,
            19,
            r=3,
            fill="#EDE9FE" if is_sel else "#F1F5F9",
            stroke="head_stroke" if is_sel else "#CBD5E1",
            lw=1.3 if is_sel else 0.8,
        )
        draw_text(
            ctx,
            ms_x0 + mi * (ms_w + ms_gap) + w_cur / 2,
            sel_y + 9.5,
            ml,
            size=9.3,
            bold=is_sel,
            color="head_dark" if is_sel else "text_muted",
            align="center",
            valign="middle",
        )

    draw_box(ctx, dx + 10, ro_y + 94, dw - 20, 42, r=5, fill="head_fill", stroke="head_stroke", lw=1.15)
    draw_runs(
        ctx,
        dcx,
        ro_y + 108,
        [("Bounded Gate:  ", "S"), ("z", "B"), ("t", "i_"), (" = tanh(·)", "r")],
        base_size=11.2,
        color="head_dark",
    )
    draw_runs(
        ctx,
        dcx,
        ro_y + 126,
        [("z", "B"), ("t", "i_"), (" ∈ [−1, 1]", "u"), ("256", "r^"), ("  (signed features)", "s")],
        base_size=10.5,
        color="text_mid",
    )

    # Policy Head (Actor)
    act_y, act_h = top_y + 230, 144
    draw_poly_arrow(ctx, [(dcx, ro_y + ro_h), (dcx, act_y)], color="head_stroke", lw=1.4, head_size=6.0)
    draw_box(ctx, dx, act_y, dw, act_h, r=6, fill="head_fill", stroke="head_stroke", lw=1.3, shadow=True)
    draw_text(ctx, dcx, act_y + 18, "Policy Head (Actor)", size=12.8, bold=True, color="head_dark", align="center", valign="middle")
    draw_text(ctx, dcx, act_y + 37, "Linear(256 → |A|)   [Orthogonal g=1]", size=10.6, color="text_mid", align="center", valign="middle")

    draw_box(ctx, dx + 9, act_y + 50, dw - 18, 48, r=4, fill="#FFFFFF", stroke="#C4B5FD", lw=0.9)
    draw_text(ctx, dx + 15, act_y + 64, "• Discrete: 91 (Classic) / 12 (Jerk)", size=10.3, color="text_dark", valign="middle")
    draw_runs(
        ctx,
        dx + 15,
        act_y + 84,
        [("• Continuous: ", "s"), ("Normal", "i"), ("(μ, softplus(σ))", "r")],
        base_size=10.5,
        color="text_dark",
        align="left",
    )

    draw_rich_pill(
        ctx,
        dcx,
        act_y + 120,
        [("Action  ", "S"), ("a", "I"), ("t", "i_"), (" ∼ ", "u"), ("π", "i"), ("θ", "i_"), ("(· | ", "r"), ("o", "I"), ("t−N+1:t", "r_"), (")", "r")],
        size=10.8,
        fill="#FFFFFF",
        stroke="head_stroke",
        color="head_dark",
    )

    # Value Head (Critic)
    crt_y, crt_h = top_y + 396, 114
    split_ro_y = ro_y + ro_h + 10
    ctx.save()
    ctx.arc(dcx, split_ro_y, 2.8, 0, 2 * math.pi)
    set_color(ctx, "head_stroke")
    ctx.fill()
    ctx.restore()
    draw_poly_arrow(
        ctx,
        [(dcx, split_ro_y), (pd_x + 5, split_ro_y), (pd_x + 5, crt_y + crt_h / 2), (dx, crt_y + crt_h / 2)],
        color="val_stroke",
        lw=1.3,
        head_size=5.8,
    )

    draw_box(ctx, dx, crt_y, dw, crt_h, r=6, fill="val_fill", stroke="val_stroke", lw=1.3, shadow=True)
    draw_text(ctx, dcx, crt_y + 19, "Value Head (Critic)", size=12.8, bold=True, color="val_dark", align="center", valign="middle")
    draw_text(ctx, dcx, crt_y + 41, "Linear(256 → 1)   [Orthogonal g=1]", size=10.6, color="text_mid", align="center", valign="middle")
    draw_text(ctx, dcx, crt_y + 62, "Unbounded Scalar Return Estimate", size=10.4, color="text_mid", align="center", valign="middle")
    draw_rich_pill(
        ctx,
        dcx,
        crt_y + 89,
        [("State Value  ", "S"), ("V", "i"), ("θ", "i_"), ("(", "r"), ("o", "I"), ("t−N+1:t", "r_"), (")", "r")],
        size=10.8,
        fill="#FFFFFF",
        stroke="val_stroke",
        color="val_dark",
    )

    # =========================================================================
    # PANEL (e): BOTTOM CLOSED-LOOP TRAINING & 4-STAGE EVALUATION SUITE
    # =========================================================================
    by = pe_y + 44
    bh = 104

    # 1. Closed-Loop Env Step Card
    e1_x, e1_w = pe_x + 14, 232
    draw_box(ctx, e1_x, by, e1_w, bh, r=6, fill="ego_fill", stroke="ego_stroke", lw=1.2, shadow=True)
    draw_text(ctx, e1_x + e1_w / 2, by + 18, "Closed-Loop Env Step", size=12.4, bold=True, color="ego_dark", align="center", valign="middle")
    draw_text(ctx, e1_x + e1_w / 2, by + 40, "1024+ Parallel Agents in C", size=10.8, color="text_dark", align="center", valign="middle")
    draw_text(ctx, e1_x + e1_w / 2, by + 60, "Classic / Jerk Vehicle Dynamics", size=10.6, color="text_mid", align="center", valign="middle")
    draw_runs(
        ctx,
        e1_x + e1_w / 2,
        by + 84,
        [("Emit  (", "s"), ("o", "I"), ("t+1", "r_"), (", ", "r"), ("r", "i"), ("t", "i_"), (", done, trunc)", "s")],
        base_size=11.0,
        color="ego_dark",
    )

    # 2. Compact Prefix & Rollout Storage
    e2_x, e2_w = e1_x + e1_w + 20, 270
    draw_poly_arrow(ctx, [(e1_x + e1_w, by + bh / 2), (e2_x, by + bh / 2)], color="ppo_stroke", lw=1.4, head_size=6.0)
    draw_box(ctx, e2_x, by, e2_w, bh, r=6, fill="#FFFFFF", stroke="ppo_stroke", lw=1.2, shadow=True)
    draw_text(ctx, e2_x + e2_w / 2, by + 18, "1× Compact Rollout Storage", size=12.4, bold=True, color="ego_dark", align="center", valign="middle")
    draw_text(ctx, e2_x + e2_w / 2, by + 40, "Rollout [Seg, T=32, 1121] + V-Trace GAE", size=10.6, color="text_dark", align="center", valign="middle")
    draw_runs(
        ctx,
        e2_x + e2_w / 2,
        by + 61,
        [("+ (N−1) ", "S"), ("sequence_prefixes", "M"), (" & ", "s"), ("resets", "M")],
        base_size=10.4,
        color="ppo_stroke",
    )
    draw_text(ctx, e2_x + e2_w / 2, by + 83, "On-Demand Window Reconstruct (No N× RAM)", size=10.3, color="text_mid", align="center", valign="middle")

    # 3. Balanced K-Chunk Sequence PPO Optimizer
    e3_x, e3_w = e2_x + e2_w + 20, 354
    draw_poly_arrow(ctx, [(e2_x + e2_w, by + bh / 2), (e3_x, by + bh / 2)], color="ppo_stroke", lw=1.4, head_size=6.0)
    draw_box(ctx, e3_x, by, e3_w, bh, r=6, fill="ppo_fill", stroke="ppo_stroke", lw=1.3, shadow=True)
    draw_text(ctx, e3_x + e3_w / 2, by + 18, "Balanced K-Chunk Sequence PPO Update", size=12.4, bold=True, color="ego_dark", align="center", valign="middle")
    draw_runs(
        ctx,
        e3_x + e3_w / 2,
        by + 40,
        [("1. Full-Minibatch Advantage Norm  ", "s"), ("Â", "I"), ("  (M = 32,768)", "s")],
        base_size=10.7,
        color="text_dark",
    )
    draw_runs(
        ctx,
        e3_x + e3_w / 2,
        by + 62,
        [
            ("2. Split K Chunks:  ", "s"),
            ("∑", "u"),
            ("k ", "i_"),
            ("(|C", "r"),
            ("k", "i_"),
            ("|/M) · ", "r"),
            ("∇", "u"),
            ("θ ", "i_"),
            ("L", "I"),
            ("PPO", "r_"),
            ("(π", "r"),
            ("θ", "i_"),
            (", V", "r"),
            ("θ", "i_"),
            (")", "r"),
        ],
        base_size=10.8,
        color="ego_dark",
    )
    draw_runs(
        ctx,
        e3_x + e3_w / 2,
        by + 84,
        [("3. DDP ", "S"), ("all_reduce", "M"), (" Expert Load (", "S"), ("expert_i_fraction", "M"), (")", "S")],
        base_size=9.8,
        color="moe_dark",
    )

    # 4. Rigorous 4-Stage Checkpoint Evaluation Suite
    e4_x, e4_w = e3_x + e3_w + 22, pe_x + pe_w - (e3_x + e3_w + 22) - 14
    draw_poly_arrow(ctx, [(e3_x + e3_w, by + bh / 2), (e4_x, by + bh / 2)], color="eval_stroke", lw=1.5, head_size=6.2)
    draw_rich_pill(
        ctx,
        e3_x + e3_w + 11,
        by + bh / 2 - 17,
        [("θ", "i"), ("*", "r^")],
        size=10.6,
        fill="#DCFCE7",
        stroke="eval_stroke",
        color="eval_dark",
        pad_x=6,
        pad_y=2,
    )

    draw_box(ctx, e4_x, by, e4_w, bh, r=6, fill="eval_fill", stroke="eval_stroke", lw=1.35, shadow=True)
    draw_text(ctx, e4_x + e4_w / 2, by + 17, "Four-Stage Frozen Checkpoint Evaluation", size=12.4, bold=True, color="eval_dark", align="center", valign="middle")

    stages = [
        ("1. Sanity", "10 Basic Maps"),
        ("2. Self-Play", "Safe Compl."),
        ("3. WOSAC", "GPU 32-Rollout"),
        ("4. Human-Replay", "SDC + Log"),
    ]
    sw = (e4_w - 20 - 3 * 6) / 4.0
    for si, (stitle, ssub) in enumerate(stages):
        sx = e4_x + 10 + si * (sw + 6)
        draw_box(ctx, sx, by + 32, sw, 62, r=4, fill="#FFFFFF", stroke="#86EFAC", lw=1.0)
        draw_text(ctx, sx + sw / 2, by + 51, stitle, size=10.5, bold=True, color="eval_dark", align="center", valign="middle")
        draw_text(ctx, sx + sw / 2, by + 74, ssub, size=9.7, color="text_mid", align="center", valign="middle")

    # =========================================================================
    # MIDDLE CORRIDOR (y = 540..580): ZERO-OVERLAP CLOSED-LOOP BUSES!
    # =========================================================================
    # Notice Panel (e) title starts at pe_x + 104 = 120 and ends around x = 670!
    # So x < 110 (left I/O port) and x > 690 (right parameter update port) have ZERO header text!
    corridor_y1 = 553  # Solid purple Action a_t bus
    corridor_y2 = 564  # Dashed cyan Value V_t / Rollout tuple bus

    # 1) Next-obs feedback arrow UP at x = 48 (left of Panel (e) title!)
    up_x = 48
    draw_poly_arrow(
        ctx,
        [(up_x, by), (up_x, top_y + top_h)],
        color="ego_dark",
        lw=1.65,
        head_size=6.8,
    )
    draw_rich_pill(
        ctx,
        up_x + 3,
        560,
        [("o", "I"), ("t+1", "r_")],
        size=10.2,
        fill="#DBEAFE",
        stroke="ego_stroke",
        color="ego_dark",
        pad_x=6,
        pad_y=2,
    )

    # 2) Action a_t bus from Policy Head (right margin of Panel d) -> corridor_y1 -> down at x = 90 into Closed-Loop Env Step!
    down_act_x = 90
    act_out_y = act_y + 120
    draw_poly_arrow(
        ctx,
        [
            (dx + dw, act_out_y),
            (pd_x + pd_w - 4, act_out_y),
            (pd_x + pd_w - 4, corridor_y1),
            (down_act_x, corridor_y1),
            (down_act_x, by),
        ],
        color="head_stroke",
        lw=1.45,
        head_size=6.0,
    )
    draw_rich_pill(
        ctx,
        1120,
        corridor_y1,
        [("Execute Action  ", "S"), ("a", "I"), ("t", "i_")],
        size=10.0,
        fill="#F5F3FF",
        stroke="head_stroke",
        color="head_dark",
        pad_x=8,
        pad_y=2,
    )

    # 3) Rollout value/logprob bus from Value Head bottom -> corridor_y2 -> joins left of title at x = 104?
    # Even cleaner: drop into Rollout Storage via x = 708 (right of Panel e title!) -> left inside Panel (e) gap y = pe_y + 38?
    # Wait: even better! Value V_t & log pi_theta join the rollout transition right alongside Env Step at x = 104 (still < 120, completely left of Panel (e) title!), then travel horizontally with Env Step -> Rollout Storage!
    down_val_x = 104
    draw_poly_arrow(
        ctx,
        [
            (dcx, crt_y + crt_h),
            (dcx, corridor_y2),
            (down_val_x, corridor_y2),
            (down_val_x, by),
        ],
        color="val_stroke",
        lw=1.25,
        dash=[4, 3],
        head_size=5.6,
    )
    draw_rich_pill(
        ctx,
        1268,
        corridor_y2,
        [("Store (", "s"), ("V", "i"), ("t", "i_"), (", log π", "r"), ("θ", "i_"), (")", "r")],
        size=9.8,
        fill="#ECFEFF",
        stroke="val_stroke",
        color="val_dark",
        pad_x=7,
        pad_y=2,
    )

    # 4) Updated Parameters θ arrow from Balanced K-Chunk PPO Update (x = 760, right of Panel e title!) straight UP into Panel (c) MoE-Transformer!
    upd_x = 760
    draw_poly_arrow(
        ctx,
        [(upd_x, by), (upd_x, top_y + top_h)],
        color="ppo_stroke",
        lw=1.55,
        head_size=6.6,
    )
    # Place Update pill cleanly inside empty right portion of Panel (e) header bar (y = pe_y + 16), zero wire collision!
    draw_rich_pill(
        ctx,
        upd_x + 68,
        pe_y + 16,
        [("Update ", "S"), ("θ ← θ − η", "r"), ("∇", "u"), ("θ", "i_"), ("L", "I")],
        size=10.0,
        fill="#FFFFFF",
        stroke="ppo_stroke",
        color="ego_dark",
        pad_x=7,
        pad_y=2,
    )


def main():
    out_dir = Path(__file__).resolve().parents[1] / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / "tpami_moe_transformer_framework.pdf"
    svg_path = out_dir / "tpami_moe_transformer_framework.svg"
    png_path = out_dir / "tpami_moe_transformer_framework.png"

    with cairo.PDFSurface(str(pdf_path), WIDTH, HEIGHT) as surface:
        ctx = cairo.Context(surface)
        render_figure(ctx)
        surface.show_page()

    with cairo.SVGSurface(str(svg_path), WIDTH, HEIGHT) as surface:
        ctx = cairo.Context(surface)
        render_figure(ctx)
        surface.show_page()

    scale = 3
    img_surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH * scale, HEIGHT * scale)
    ctx = cairo.Context(img_surface)
    ctx.scale(scale, scale)
    render_figure(ctx)
    img_surface.write_to_png(str(png_path))

    print(f"Generated:\n  PDF: {pdf_path}\n  SVG: {svg_path}\n  PNG: {png_path}")


if __name__ == "__main__":
    main()

"""Build Figure 1 (Research Framework / Technical Roadmap) for Hong Kong 2020 study.

Generates:
  1. Four real Hong Kong 7-district inset maps in results/figures/assets/:
     - hk_inset_grid_blue.png      (500m grid cells + district boundary)
     - hk_inset_urgency_red.png    (500m urgency tier choropleth + district boundary)
     - hk_inset_buildings.png      (Kowloon dense building footprints zoom)
     - hk_inset_roads.png          (7-district 4-tier truck road network topology)
  2. Self-contained editable draw.io XML:
     - results/figures/fig1_research_framework.drawio
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from shapely.geometry import box

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
PROCESSED = BASE_DIR / "data" / "processed"
ASSETS_DIR = BASE_DIR / "results" / "figures" / "assets"
OUT_DRAWIO = BASE_DIR / "results" / "figures" / "fig1_research_framework.drawio"


def render_insets() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    grid = gpd.read_file(PROCESSED / "study_grid_500m.gpkg").to_crs(2326)
    dists = gpd.read_file(PROCESSED / "study_districts.gpkg").to_crs(2326)
    core = grid[grid["is_core_cell"] == 1].copy()

    xmin, ymin, xmax, ymax = dists.total_bounds
    pad_x, pad_y = 600.0, 600.0

    # 1. Blue 500m grid inset
    fig, ax = plt.subplots(figsize=(3.2, 2.75), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    core.plot(ax=ax, facecolor="#9ecae1", edgecolor="#31688e", lw=0.35, zorder=2)
    dists.boundary.plot(ax=ax, color="#222222", lw=0.75, zorder=4)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS_DIR / "hk_inset_grid_blue.png", dpi=200, facecolor="white")
    plt.close(fig)

    # 2. Red urgency 500m grid inset
    tier_order = ["常规紧迫", "中度紧迫", "高度紧迫", "极度紧迫"]
    tier_colors = ["#fcd5ce", "#f4978e", "#e5383b", "#a4161a"]
    fig, ax = plt.subplots(figsize=(3.2, 2.75), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for tier, col in zip(tier_order, tier_colors):
        sub = core[core["urgency_tier"] == tier]
        if len(sub) > 0:
            sub.plot(ax=ax, facecolor=col, edgecolor="#7a7a7a", lw=0.3, zorder=2)
    dists.boundary.plot(ax=ax, color="#222222", lw=0.75, zorder=4)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS_DIR / "hk_inset_urgency_red.png", dpi=200, facecolor="white")
    plt.close(fig)

    # 3. Buildings dense urban zoom (Kowloon Mong Kok / Yau Ma Tei)
    bldgs = gpd.read_file(PROCESSED / "study_buildings.gpkg").to_crs(2326)
    cx, cy = 835650.0, 819600.0
    hw, hh = 560.0, 385.0
    win = box(cx - hw - 40, cy - hh - 40, cx + hw + 40, cy + hh + 40)
    bld_sub = bldgs.iloc[bldgs.sindex.query(win, predicate="intersects")]
    fig, ax = plt.subplots(figsize=(3.6, 2.48), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    bld_sub.plot(ax=ax, facecolor="#b8d4ec", edgecolor="#4a81b5", lw=0.45, zorder=2)
    ax.set_xlim(cx - hw, cx + hw)
    ax.set_ylim(cy - hh, cy + hh)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS_DIR / "hk_inset_buildings.png", dpi=200, facecolor="white")
    plt.close(fig)

    # 4. 7-district truck road network topology
    roads = gpd.read_file(PROCESSED / "study_roads_truck_topo.gpkg").to_crs(2326)
    fig, ax = plt.subplots(figsize=(3.6, 2.48), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    roads.plot(ax=ax, color="#2b2b2b", lw=0.42, zorder=2)
    dists.boundary.plot(ax=ax, color="#666666", lw=0.6, linestyle="--", zorder=3)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS_DIR / "hk_inset_roads.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("[OK] Rendered 4 Hong Kong 2020 inset maps.")


def encode_img_data_uri(path: Path, max_w: int, keep_alpha: bool = False) -> str:
    """Resize and compress image to compact marker-less base64 data URI for draw.io."""
    img = Image.open(path)
    if keep_alpha:
        img = img.convert("RGBA")
        # Trim transparent border tightly
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
    else:
        img = img.convert("RGB")

    if img.width > max_w:
        nh = max(1, int(round(img.height * max_w / img.width)))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    if keep_alpha:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        # Quantized palette PNG keeps sharp vector/map lines tiny (~12-25 KB)
        img.quantize(colors=128, method=Image.Quantize.MEDIANCUT).save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime},{b64}"


def build_drawio() -> None:
    uri_grid = encode_img_data_uri(ASSETS_DIR / "hk_inset_grid_blue.png", max_w=460, keep_alpha=False)
    uri_urg = encode_img_data_uri(ASSETS_DIR / "hk_inset_urgency_red.png", max_w=460, keep_alpha=False)
    uri_bld = encode_img_data_uri(ASSETS_DIR / "hk_inset_buildings.png", max_w=520, keep_alpha=False)
    uri_rd = encode_img_data_uri(ASSETS_DIR / "hk_inset_roads.png", max_w=520, keep_alpha=False)
    uri_drone = encode_img_data_uri(ASSETS_DIR / "drone_hexacopter_icon.png", max_w=260, keep_alpha=True)
    uri_truck = encode_img_data_uri(ASSETS_DIR / "truck_icon.png", max_w=280, keep_alpha=True)

    F = "fontFamily=Times New Roman,SimSun,serif;fontColor=#1A1A1A;"

    # Helper for stacked cards (3 layered offset boxes back -> mid -> front)
    def stacked_card(cid: str, label: str, x: int, y: int, w: int, h: int, parent: str) -> str:
        return f"""
        <mxCell id="{cid}_b2" value="" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#E6B8B5;strokeWidth=1.1;pointerEvents=0;" vertex="1" parent="{parent}">
          <mxGeometry x="{x + 12}" y="{y - 8}" width="{w}" height="{h}" as="geometry" />
        </mxCell>
        <mxCell id="{cid}_b1" value="" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#D28984;strokeWidth=1.2;pointerEvents=0;" vertex="1" parent="{parent}">
          <mxGeometry x="{x + 6}" y="{y - 4}" width="{w}" height="{h}" as="geometry" />
        </mxCell>
        <mxCell id="{cid}" value="{label}" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#B85450;strokeWidth=1.5;{F}fontSize=14;" vertex="1" parent="{parent}">
          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" />
        </mxCell>"""

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="drawio" version="26.0.0">
  <diagram name="图1-总体研究框架" id="fig1-hk2020-framework">
    <mxGraphModel dx="1200" dy="940" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1200" pageHeight="940" math="0" shadow="0" background="#FFFFFF">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />

        <!-- ==================== SECTION I ==================== -->
        <mxCell id="sec1_hdr" value="&lt;b&gt;一、应急医疗物资需求紧迫性评估体系&lt;/b&gt;" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#D4A017;strokeWidth=1.8;{F}fontSize=16;" vertex="1" parent="1">
          <mxGeometry x="20" y="16" width="380" height="36" as="geometry" />
        </mxCell>

        <mxCell id="sec1_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=none;strokeColor=#4A5568;strokeWidth=1.5;dashed=1;dashPattern=8 5;" vertex="1" parent="1">
          <mxGeometry x="20" y="62" width="560" height="398" as="geometry" />
        </mxCell>

        <!-- 4 data inputs -->
        <mxCell id="s1_d1" value="医疗可达性" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#B85450;strokeWidth=1.2;{F}fontSize=14;" vertex="1" parent="sec1_box">
          <mxGeometry x="16" y="18" width="124" height="40" as="geometry" />
        </mxCell>
        <mxCell id="s1_d2" value="多类 POI" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#B85450;strokeWidth=1.2;{F}fontSize=14;" vertex="1" parent="sec1_box">
          <mxGeometry x="150" y="18" width="124" height="40" as="geometry" />
        </mxCell>
        <mxCell id="s1_d3" value="人口密度" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#B85450;strokeWidth=1.2;{F}fontSize=14;" vertex="1" parent="sec1_box">
          <mxGeometry x="284" y="18" width="124" height="40" as="geometry" />
        </mxCell>
        <mxCell id="s1_d4" value="传染病病例数" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#B85450;strokeWidth=1.2;{F}fontSize=14;" vertex="1" parent="sec1_box">
          <mxGeometry x="418" y="18" width="126" height="40" as="geometry" />
        </mxCell>

        <!-- Multi-source DB cylinder -->
        <mxCell id="s1_db" value="&lt;b&gt;多源异构时空数据&lt;/b&gt;" style="shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;size=10;fillColor=#FFFFFF;strokeColor=#A64D49;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="sec1_box">
          <mxGeometry x="150" y="92" width="260" height="44" as="geometry" />
        </mxCell>

        <!-- Converging lines from 4 inputs to DB -->
        <mxCell id="s1_e1" value="" style="edgeStyle=none;html=1;strokeColor=#333333;strokeWidth=1.1;endArrow=none;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec1_box" source="s1_d1" target="s1_db">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s1_e2" value="" style="edgeStyle=none;html=1;strokeColor=#333333;strokeWidth=1.1;endArrow=none;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec1_box" source="s1_d2" target="s1_db">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s1_e3" value="" style="edgeStyle=none;html=1;strokeColor=#333333;strokeWidth=1.1;endArrow=none;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec1_box" source="s1_d3" target="s1_db">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s1_e4" value="" style="edgeStyle=none;html=1;strokeColor=#333333;strokeWidth=1.1;endArrow=none;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec1_box" source="s1_d4" target="s1_db">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Left Map Card: Grid DB -->
        <mxCell id="s1_card1" value="" style="rounded=1;arcSize=12;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#C98A82;strokeWidth=1.2;" vertex="1" parent="sec1_box">
          <mxGeometry x="14" y="154" width="230" height="228" as="geometry" />
        </mxCell>
        <mxCell id="s1_img1" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_grid};" vertex="1" parent="s1_card1">
          <mxGeometry x="10" y="10" width="210" height="180" as="geometry" />
        </mxCell>
        <mxCell id="s1_lbl1" value="栅格单元多源时空数据库" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=13;" vertex="1" parent="s1_card1">
          <mxGeometry x="10" y="194" width="210" height="26" as="geometry" />
        </mxCell>

        <!-- Right Map Card: Urgency Index -->
        <mxCell id="s1_card2" value="" style="rounded=1;arcSize=12;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#C98A82;strokeWidth=1.2;" vertex="1" parent="sec1_box">
          <mxGeometry x="316" y="154" width="230" height="228" as="geometry" />
        </mxCell>
        <mxCell id="s1_img2" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_urg};" vertex="1" parent="s1_card2">
          <mxGeometry x="10" y="10" width="210" height="180" as="geometry" />
        </mxCell>
        <mxCell id="s1_lbl2" value="应急物资需求紧迫指数" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=13;" vertex="1" parent="s1_card2">
          <mxGeometry x="10" y="194" width="210" height="26" as="geometry" />
        </mxCell>

        <!-- Arrow & label between map cards -->
        <mxCell id="s1_mid_lbl" value="可达性分析&lt;br&gt;熵权法" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=12;" vertex="1" parent="sec1_box">
          <mxGeometry x="244" y="228" width="72" height="36" as="geometry" />
        </mxCell>
        <mxCell id="s1_e5" value="" style="edgeStyle=none;html=1;strokeColor=#222222;strokeWidth=1.4;endArrow=block;endFill=1;endSize=7;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" edge="1" parent="sec1_box" source="s1_card1" target="s1_card2">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- ==================== SECTION II ==================== -->
        <mxCell id="sec2_hdr" value="&lt;b&gt;二、空地协同配送模型建立&lt;/b&gt;" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#D4A017;strokeWidth=1.8;{F}fontSize=16;" vertex="1" parent="1">
          <mxGeometry x="604" y="16" width="290" height="36" as="geometry" />
        </mxCell>

        <mxCell id="sec2_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=none;strokeColor=#4A5568;strokeWidth=1.5;dashed=1;dashPattern=8 5;" vertex="1" parent="1">
          <mxGeometry x="604" y="62" width="576" height="398" as="geometry" />
        </mxCell>

        <!-- Building Data GIS Panel -->
        <mxCell id="s2_bld_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=1.2;" vertex="1" parent="sec2_box">
          <mxGeometry x="14" y="14" width="266" height="206" as="geometry" />
        </mxCell>
        <mxCell id="s2_bld_hdr" value="建筑物数据" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=1.0;{F}fontSize=13;" vertex="1" parent="s2_bld_box">
          <mxGeometry x="0" y="0" width="266" height="26" as="geometry" />
        </mxCell>
        <mxCell id="s2_bld_img" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_bld};" vertex="1" parent="s2_bld_box">
          <mxGeometry x="4" y="28" width="258" height="176" as="geometry" />
        </mxCell>

        <!-- Road Network GIS Panel -->
        <mxCell id="s2_rd_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=1.2;" vertex="1" parent="sec2_box">
          <mxGeometry x="296" y="14" width="266" height="206" as="geometry" />
        </mxCell>
        <mxCell id="s2_rd_hdr" value="路网数据" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=1.0;{F}fontSize=13;" vertex="1" parent="s2_rd_box">
          <mxGeometry x="0" y="0" width="266" height="26" as="geometry" />
        </mxCell>
        <mxCell id="s2_rd_img" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_rd};" vertex="1" parent="s2_rd_box">
          <mxGeometry x="4" y="28" width="258" height="176" as="geometry" />
        </mxCell>

        <!-- Bottom Model Box -->
        <mxCell id="s2_model_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#888888;strokeWidth=1.1;" vertex="1" parent="sec2_box">
          <mxGeometry x="14" y="246" width="548" height="138" as="geometry" />
        </mxCell>

        <!-- Drone & label -->
        <mxCell id="s2_drone_lbl" value="&lt;b&gt;静态与动态避障&lt;/b&gt;" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="6" y="34" width="114" height="24" as="geometry" />
        </mxCell>
        <mxCell id="s2_drone_img" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_drone};" vertex="1" parent="s2_model_box">
          <mxGeometry x="18" y="64" width="90" height="62" as="geometry" />
        </mxCell>

        <!-- 3 interlocking objective circles -->
        <mxCell id="s2_c1" value="最小化&lt;br&gt;配送时间" style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=none;strokeColor=#1F6E9C;strokeWidth=2.0;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="132" y="10" width="96" height="96" as="geometry" />
        </mxCell>
        <mxCell id="s2_c2" value="最小化&lt;br&gt;配送成本" style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=none;strokeColor=#1F6E9C;strokeWidth=2.0;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="220" y="10" width="96" height="96" as="geometry" />
        </mxCell>
        <mxCell id="s2_c3" value="最小化&lt;br&gt;紧迫度" style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=none;strokeColor=#1F6E9C;strokeWidth=2.0;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="308" y="10" width="96" height="96" as="geometry" />
        </mxCell>
        <!-- Thick horizontal constraint bar + TW label -->
        <mxCell id="s2_tw_bar" value="" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#1A1A1A;strokeColor=none;" vertex="1" parent="s2_model_box">
          <mxGeometry x="124" y="110" width="290" height="4" as="geometry" />
        </mxCell>
        <mxCell id="s2_tw_lbl" value="&lt;b&gt;软时间窗、硬时间窗&lt;/b&gt;" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="174" y="114" width="190" height="22" as="geometry" />
        </mxCell>

        <!-- Truck & label -->
        <mxCell id="s2_truck_lbl" value="&lt;b&gt;拓扑加权路网&lt;/b&gt;" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;{F}fontSize=13;" vertex="1" parent="s2_model_box">
          <mxGeometry x="430" y="34" width="110" height="24" as="geometry" />
        </mxCell>
        <mxCell id="s2_truck_img" value="" style="shape=image;html=1;imageAspect=1;aspect=fixed;image={uri_truck};" vertex="1" parent="s2_model_box">
          <mxGeometry x="428" y="68" width="108" height="58" as="geometry" />
        </mxCell>

        <!-- Connectors from GIS panels down into Model Box (strictly vertical) -->
        <mxCell id="s2_e1" value="" style="edgeStyle=none;html=1;strokeColor=#222222;strokeWidth=1.5;startArrow=oval;startFill=1;startSize=5;endArrow=block;endFill=1;endSize=6;exitX=0.2368;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec2_box" source="s2_bld_box" target="s2_drone_lbl">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s2_e2" value="" style="edgeStyle=none;html=1;strokeColor=#222222;strokeWidth=1.5;startArrow=oval;startFill=1;startSize=5;endArrow=block;endFill=1;endSize=6;exitX=0.7632;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="sec2_box" source="s2_rd_box" target="s2_truck_lbl">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- ==================== SECTION III ==================== -->
        <mxCell id="sec3_hdr" value="&lt;b&gt;三、改进 NSGA-II 求解与决策支持&lt;/b&gt;" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#D4A017;strokeWidth=1.8;{F}fontSize=16;" vertex="1" parent="1">
          <mxGeometry x="420" y="476" width="360" height="36" as="geometry" />
        </mxCell>

        <mxCell id="sec3_box" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=none;strokeColor=#4A5568;strokeWidth=1.5;dashed=1;dashPattern=8 5;" vertex="1" parent="1">
          <mxGeometry x="20" y="522" width="1160" height="398" as="geometry" />
        </mxCell>

        <!-- Left Panel: Algorithm Solving -->
        <mxCell id="s3_left" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#999999;strokeWidth=1.1;" vertex="1" parent="sec3_box">
          <mxGeometry x="16" y="16" width="564" height="366" as="geometry" />
        </mxCell>
        <mxCell id="s3_l_hdr" value="&lt;b&gt;算法求解&lt;/b&gt;" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;fontFamily=Times New Roman,SimSun,serif;fontSize=16;fontColor=#C0392B;" vertex="1" parent="s3_left">
          <mxGeometry x="212" y="10" width="140" height="28" as="geometry" />
        </mxCell>

        <mxCell id="s3_n1" value="染色体编码" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5E9E47;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="52" y="58" width="136" height="42" as="geometry" />
        </mxCell>
        <mxCell id="s3_n2" value="种群初始化" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5E9E47;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="52" y="158" width="136" height="42" as="geometry" />
        </mxCell>
        <mxCell id="s3_n3" value="非支配排序与拥挤距离" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5E9E47;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="18" y="264" width="204" height="42" as="geometry" />
        </mxCell>

        <mxCell id="s3_ann1" value="&lt;b&gt;引入基于精英档案的记忆回溯策略&lt;/b&gt;" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#3D7A2A;strokeWidth=1.4;dashed=1;dashPattern=4 3;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="244" y="54" width="296" height="36" as="geometry" />
        </mxCell>
        <mxCell id="s3_n4" value="选择算子" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5E9E47;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="332" y="108" width="120" height="42" as="geometry" />
        </mxCell>
        <mxCell id="s3_n5" value="交叉与变异" style="rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5E9E47;strokeWidth=1.4;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="332" y="264" width="120" height="42" as="geometry" />
        </mxCell>
        <mxCell id="s3_ann2" value="&lt;b&gt;设计基于多维成本效益的定向变异因子&lt;/b&gt;" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#3D7A2A;strokeWidth=1.4;dashed=1;dashPattern=4 3;{F}fontSize=14;" vertex="1" parent="s3_left">
          <mxGeometry x="228" y="318" width="320" height="36" as="geometry" />
        </mxCell>

        <mxCell id="s3_e1" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_left" source="s3_n1" target="s3_n2">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s3_e2" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_left" source="s3_n2" target="s3_n3">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s3_e3" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" edge="1" parent="s3_left" source="s3_n3" target="s3_n4">
          <mxGeometry relative="1" as="geometry">
            <Array as="points">
              <mxPoint x="276" y="285" />
              <mxPoint x="276" y="129" />
            </Array>
          </mxGeometry>
        </mxCell>
        <mxCell id="s3_e4" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_left" source="s3_n4" target="s3_n5">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Transition Block Arrow -->
        <mxCell id="s3_arr" value="" style="shape=singleArrow;whiteSpace=wrap;html=1;arrowWidth=0.45;arrowSize=0.45;fillColor=#FFFFFF;strokeColor=#4A5568;strokeWidth=1.6;" vertex="1" parent="sec3_box">
          <mxGeometry x="592" y="172" width="58" height="54" as="geometry" />
        </mxCell>

        <!-- Right Panel: Algorithm & Mode Validation -->
        <mxCell id="s3_right" value="" style="rounded=0;whiteSpace=wrap;html=1;container=1;pointerEvents=0;fillColor=#FFFFFF;strokeColor=#999999;strokeWidth=1.1;" vertex="1" parent="sec3_box">
          <mxGeometry x="662" y="16" width="482" height="366" as="geometry" />
        </mxCell>
        <mxCell id="s3_r_hdr" value="&lt;b&gt;算法与协同配送模式验证&lt;/b&gt;" style="text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;fontFamily=Times New Roman,SimSun,serif;fontSize=16;fontColor=#C0392B;" vertex="1" parent="s3_right">
          <mxGeometry x="121" y="10" width="240" height="28" as="geometry" />
        </mxCell>

        {stacked_card("s3_v1", "算法收敛性验证", 136, 66, 210, 42, "s3_right")}
        {stacked_card("s3_v2", "改进算法消融实验", 118, 142, 246, 42, "s3_right")}
        {stacked_card("s3_v3", "多目标优化算法对比实验", 100, 218, 282, 42, "s3_right")}
        {stacked_card("s3_v4", "协同配送效能验证", 82, 294, 318, 42, "s3_right")}

        <mxCell id="s3_ve1" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_right" source="s3_v1" target="s3_v2">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s3_ve2" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_right" source="s3_v2" target="s3_v3">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>
        <mxCell id="s3_ve3" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#222222;strokeWidth=1.2;endArrow=block;endFill=1;endSize=7;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" edge="1" parent="s3_right" source="s3_v3" target="s3_v4">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""
    OUT_DRAWIO.write_text(xml, encoding="utf-8")
    print(f"[OK] Wrote self-contained Fig 1 XML -> {OUT_DRAWIO} ({OUT_DRAWIO.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    render_insets()
    build_drawio()

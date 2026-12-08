from qgis.core import (
    QgsProject, QgsPrintLayout, QgsLayoutItemMap, QgsLayoutItemScaleBar,
    QgsLayoutItemLabel, QgsLayoutItemLegend, QgsLayoutItemPicture,
    QgsLayoutPoint, QgsLayoutSize, QgsLayoutMeasurement, QgsUnitTypes, QgsRectangle,
    QgsLayoutExporter, QgsLegendStyle, QgsFillSymbol, QgsLayoutItemMapOverview,
    QgsCoordinateReferenceSystem, QgsMapLayerLegendUtils,
    QgsRasterShader, QgsColorRampShader, QgsSingleBandPseudoColorRenderer
)
from qgis.PyQt.QtGui import QColor, QFont
from qgis.PyQt.QtCore import Qt
import os

proj = QgsProject.instance()
crs_2326 = QgsCoordinateReferenceSystem("EPSG:2326")
proj.setCrs(crs_2326)

# Restore canonical layer names by ID prefix / source matching so repeated runs are idempotent
CANONICAL_PREFIXES = [
    ("study_depot_2020", "study_depot_2020"),
    ("study_demand_top21_2020", "study_demand_top21_2020"),
    ("study_hospitals_public_2020", "study_hospitals_public_2020"),
    ("study_roads_truck_topo", "study_roads_truck_topo"),
    ("study_grid_500m", "study_grid_500m"),
    ("study_districts", "study_districts"),
    ("study_hosp_access_50m", "study_hosp_access_50m"),
    ("study_mnr_gs2019_4342_hk_2326", "study_mnr_gs2019_4342_hk_2326"),
    ("study_mnr_gs2019_4343_hk_2326", "study_mnr_gs2019_4343_hk_2326"),
]
for lyr in proj.mapLayers().values():
    src = lyr.source()
    for fname, cname in CANONICAL_PREFIXES:
        if fname in src and lyr.name() != cname:
            lyr.setName(cname)

def get_layer(name):
    lst = proj.mapLayersByName(name)
    return lst[0] if lst else None

l_depot = get_layer("study_depot_2020")
l_dem = get_layer("study_demand_top21_2020")
l_hosp = get_layer("study_hospitals_public_2020")
l_roads = get_layer("study_roads_truck_topo")
l_grid = get_layer("study_grid_500m")
l_dist = get_layer("study_districts")
l_acc = get_layer("study_hosp_access_50m")
l_mnr42 = get_layer("study_mnr_gs2019_4342_hk_2326")
l_mnr43 = get_layer("study_mnr_gs2019_4343_hk_2326")

root = proj.layerTreeRoot()
order_names = [
    "study_depot_2020",
    "study_demand_top21_2020",
    "study_hospitals_public_2020",
    "study_roads_truck_topo",
    "study_grid_500m",
    "study_districts",
    "study_hosp_access_50m",
    "study_mnr_gs2019_4342_hk_2326",
    "study_mnr_gs2019_4343_hk_2326",
]
ordered_layers = [get_layer(n) for n in order_names if get_layer(n) is not None]
root.setHasCustomLayerOrder(True)
root.setCustomLayerOrder(ordered_layers)

for lyr, vis in [
    (l_depot, True),
    (l_dem, True),
    (l_hosp, True),
    (l_roads, True),
    (l_grid, True),
    (l_dist, False),
    (l_acc, False),
    (l_mnr42, True),
    (l_mnr43, False),
]:
    if lyr is not None:
        node = root.findLayer(lyr.id())
        if node is not None:
            node.setItemVisibilityChecked(vis)

if l_grid is not None:
    l_grid.setOpacity(0.86)
if l_mnr42 is not None:
    l_mnr42.setOpacity(0.38)

north_svg = None
for rdir, _, files in os.walk(r"D:\software"):
    for fn in files:
        if fn == "NorthArrow_02.svg":
            north_svg = os.path.join(rdir, fn)
            break
    if north_svg:
        break

def add_north_arrow(layout, x, y, w=8, h=11):
    if north_svg:
        pic = QgsLayoutItemPicture(layout)
        pic.setPicturePath(north_svg)
        pic.setSvgFillColor(QColor("#111111"))
        pic.setSvgStrokeColor(QColor("#111111"))
        pic.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
        pic.attemptResize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
        layout.addLayoutItem(pic)

def add_linear_scalebar(layout, map_item, x, y, units_per_seg=2.0, segs_right=3, label="km"):
    sb = QgsLayoutItemScaleBar(layout)
    sb.setLinkedMap(map_item)
    sb.setStyle("Single Box")
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setUnitLabel(label)
    sb.setNumberOfSegments(segs_right)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(units_per_seg)
    sb.setHeight(2.4)
    sb.setLineWidth(0.35)
    sb.setFont(QFont("Microsoft YaHei", 8))
    sb.setBackgroundEnabled(True)
    sb.setBackgroundColor(QColor(255, 255, 255, 245))
    sb.setBoxContentSpace(1.2)
    sb.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    sb.update()
    layout.addLayoutItem(sb)
    return sb

lm = proj.layoutManager()
old = lm.layoutByName("fig_study_area_mnr_overview")
if old:
    lm.removeLayout(old)

layout = QgsPrintLayout(proj)
layout.initializeDefaults()
layout.setName("fig_study_area_mnr_overview")
page = layout.pageCollection().pages()[0]
page.setPageSize(QgsLayoutSize(297, 198, QgsUnitTypes.LayoutMillimeters))
lm.addLayout(layout)

t_lbl = QgsLayoutItemLabel(layout)
t_lbl.setText("香港九龙五区—葵青—沙田研究区范围与应急医疗物资需求紧迫性格局（2020年）")
t_lbl.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
t_lbl.setHAlign(Qt.AlignHCenter)
t_lbl.attemptMove(QgsLayoutPoint(8, 5, QgsUnitTypes.LayoutMillimeters))
t_lbl.attemptResize(QgsLayoutSize(281, 10, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(t_lbl)

# Main zoomed study area map (right panel)
m_main = QgsLayoutItemMap(layout)
m_main.setCrs(crs_2326)
m_main.setFrameEnabled(True)
m_main.setFrameStrokeWidth(QgsLayoutMeasurement(0.4, QgsUnitTypes.LayoutMillimeters))
m_main.attemptMove(QgsLayoutPoint(122, 18, QgsUnitTypes.LayoutMillimeters))
m_main.attemptResize(QgsLayoutSize(165, 148, QgsUnitTypes.LayoutMillimeters))
m_main.setKeepLayerSet(True)
m_main.setLayers([l for l in [l_depot, l_dem, l_hosp, l_roads, l_grid, l_mnr42] if l is not None])
m_main.zoomToExtent(QgsRectangle(823500, 814800, 846000, 834800))
layout.addLayoutItem(m_main)

# Overview HK SAR map (left top panel) - COMPLETE unbroken SAR boundary (GS(2019)4343)
m_over = QgsLayoutItemMap(layout)
m_over.setCrs(crs_2326)
m_over.setFrameEnabled(True)
m_over.setFrameStrokeWidth(QgsLayoutMeasurement(0.4, QgsUnitTypes.LayoutMillimeters))
m_over.attemptMove(QgsLayoutPoint(10, 18, QgsUnitTypes.LayoutMillimeters))
m_over.attemptResize(QgsLayoutSize(106, 86, QgsUnitTypes.LayoutMillimeters))
m_over.setKeepLayerSet(True)
m_over.setLayers([l for l in [l_mnr43] if l is not None])
m_over.zoomToExtent(QgsRectangle(793000, 795000, 873000, 857000))
ov = QgsLayoutItemMapOverview("StudyExtent", m_over)
ov.setLinkedMap(m_main)
sym = QgsFillSymbol.createSimple({"color": "215,25,28,35", "outline_color": "215,25,28,255", "outline_width": "0.55"})
ov.setFrameSymbol(sym)
m_over.overviews().addOverview(ov)
layout.addLayoutItem(m_over)

sub1 = QgsLayoutItemLabel(layout)
sub1.setText("(a) 香港特别行政区全图及研究区区位（GS(2019)4343 号）")
sub1.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
sub1.setHAlign(Qt.AlignHCenter)
sub1.attemptMove(QgsLayoutPoint(10, 105, QgsUnitTypes.LayoutMillimeters))
sub1.attemptResize(QgsLayoutSize(106, 7, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(sub1)

sub2 = QgsLayoutItemLabel(layout)
sub2.setText("(b) 九龙五区—葵青—沙田紧迫性等级与重点需求点（底图：GS(2019)4342 号）")
sub2.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
sub2.setHAlign(Qt.AlignHCenter)
sub2.attemptMove(QgsLayoutPoint(122, 168, QgsUnitTypes.LayoutMillimeters))
sub2.attemptResize(QgsLayoutSize(165, 7, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(sub2)

# Strictly linear graphic scale bars (线划比例尺) inside each map
add_linear_scalebar(layout, m_over, 13, 93, units_per_seg=10.0, segs_right=2, label="km")
add_linear_scalebar(layout, m_main, 232, 155, units_per_seg=2.0, segs_right=3, label="km")

# North arrows
add_north_arrow(layout, 105, 21, w=8, h=11)
add_north_arrow(layout, 275, 21, w=9, h=12)

# Clean Legend using legend/title-label custom property (does NOT rename project layers!)
leg = QgsLayoutItemLegend(layout)
leg.setLinkedMap(m_main)
leg.setAutoUpdateModel(False)
leg.setTitle("图例")
leg.setColumnCount(2)
leg.setSymbolWidth(4.5)
leg.setSymbolHeight(2.8)
leg.setStyleMargin(QgsLegendStyle.Symbol, 1.0)
leg.setStyleMargin(QgsLegendStyle.Subgroup, 1.2)
leg.setStyleFont(QgsLegendStyle.Title, QFont("Microsoft YaHei", 9, QFont.Bold))
leg.setStyleFont(QgsLegendStyle.Subgroup, QFont("Microsoft YaHei", 8, QFont.Bold))
leg.setStyleFont(QgsLegendStyle.SymbolLabel, QFont("Microsoft YaHei", 7))
model = leg.model()
root_group = model.rootGroup()
label_map = {
    "study_depot_2020": "配送中心 (Depot)",
    "study_demand_top21_2020": "分层高紧迫点 (21)",
    "study_hospitals_public_2020": "公立医院 (14)",
    "study_roads_truck_topo": "卡车路网",
    "study_grid_500m": "500m 栅格紧迫性",
}
for node in list(root_group.children()):
    if hasattr(node, "layer") and node.layer() is not None:
        nm = node.layer().name()
        if nm in ("study_mnr_gs2019_4342_hk_2326", "study_mnr_gs2019_4343_hk_2326", "study_districts", "study_hosp_access_50m"):
            root_group.removeChildNode(node)
        elif nm in label_map:
            node.setUseLayerName(False)
            node.setName(label_map[nm])
            QgsMapLayerLegendUtils.setLegendNodeUserLabel(node, 0, label_map[nm]) if nm in ("study_depot_2020", "study_demand_top21_2020", "study_roads_truck_topo") else None
            model.refreshLayerLegend(node)
leg.updateLegend()
leg.setFrameEnabled(True)
leg.setFrameStrokeWidth(QgsLayoutMeasurement(0.25, QgsUnitTypes.LayoutMillimeters))
leg.attemptMove(QgsLayoutPoint(10, 113, QgsUnitTypes.LayoutMillimeters))
leg.attemptResize(QgsLayoutSize(106, 62, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(leg)

note = QgsLayoutItemLabel(layout)
note.setText("注：该图基于自然资源部标准地图服务网站（http://bzdt.ch.mnr.gov.cn/index.html）下载的审图号为 GS(2019)4343 号和 GS(2019)4342 号的标准地图制作，底图边界完全无修改；比例尺一律采用线划比例尺。")
note.setFont(QFont("Microsoft YaHei", 8))
note.attemptMove(QgsLayoutPoint(10, 184, QgsUnitTypes.LayoutMillimeters))
note.attemptResize(QgsLayoutSize(277, 11, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(note)

layout.refresh()
out_png = r"D:\workspace\GIS_HONGKONG\study_mnr_urgency_map.png"
exporter = QgsLayoutExporter(layout)
settings = QgsLayoutExporter.ImageExportSettings()
settings.dpi = 220
res = exporter.exportToImage(out_png, settings)
print("Export result:", res, out_png)

# Style study_hosp_access_50m as clean 5-tier discrete accessibility travel time (hours)
if l_acc is not None:
    shader = QgsRasterShader()
    crs_shader = QgsColorRampShader()
    crs_shader.setColorRampType(QgsColorRampShader.Discrete)
    items = [
        QgsColorRampShader.ColorRampItem(0.05, QColor("#ffffd4"), "≤ 0.05 h (≤3 min)"),
        QgsColorRampShader.ColorRampItem(0.10, QColor("#fed98e"), "0.05 – 0.10 h"),
        QgsColorRampShader.ColorRampItem(0.15, QColor("#fe9929"), "0.10 – 0.15 h"),
        QgsColorRampShader.ColorRampItem(0.20, QColor("#d95f0e"), "0.15 – 0.20 h"),
        QgsColorRampShader.ColorRampItem(0.35, QColor("#993404"), "> 0.20 h"),
    ]
    crs_shader.setColorRampItemList(items)
    shader.setRasterShaderFunction(crs_shader)
    r_acc = QgsSingleBandPseudoColorRenderer(l_acc.dataProvider(), 1, shader)
    r_acc.setClassificationMin(0.0)
    r_acc.setClassificationMax(0.35)
    l_acc.setRenderer(r_acc)
    l_acc.setOpacity(0.86)
    l_acc.triggerRepaint()

# ------------------------------------------------------------------
# Layout 2: fig_accessibility_and_urgency (297 x 165 mm, Paper Fig. 3)
# (a) 可达性分析结果  (b) 医疗物资需求紧迫性等级 — over MNR GS(2019)4342号
# ------------------------------------------------------------------
old2 = lm.layoutByName("fig_accessibility_and_urgency")
if old2:
    lm.removeLayout(old2)

lay2 = QgsPrintLayout(proj)
lay2.initializeDefaults()
lay2.setName("fig_accessibility_and_urgency")
lay2.pageCollection().pages()[0].setPageSize(QgsLayoutSize(297, 168, QgsUnitTypes.LayoutMillimeters))
lm.addLayout(lay2)

ext_7 = QgsRectangle(823500, 814800, 846000, 834800)

m_a = QgsLayoutItemMap(lay2)
m_a.setCrs(crs_2326)
m_a.setFrameEnabled(True)
m_a.setFrameStrokeWidth(QgsLayoutMeasurement(0.35, QgsUnitTypes.LayoutMillimeters))
m_a.attemptMove(QgsLayoutPoint(10, 10, QgsUnitTypes.LayoutMillimeters))
m_a.attemptResize(QgsLayoutSize(134, 128, QgsUnitTypes.LayoutMillimeters))
m_a.setKeepLayerSet(True)
m_a.setLayers([l for l in [l_hosp, l_roads, l_acc, l_mnr42] if l is not None])
m_a.zoomToExtent(ext_7)
lay2.addLayoutItem(m_a)

m_b = QgsLayoutItemMap(lay2)
m_b.setCrs(crs_2326)
m_b.setFrameEnabled(True)
m_b.setFrameStrokeWidth(QgsLayoutMeasurement(0.35, QgsUnitTypes.LayoutMillimeters))
m_b.attemptMove(QgsLayoutPoint(153, 10, QgsUnitTypes.LayoutMillimeters))
m_b.attemptResize(QgsLayoutSize(134, 128, QgsUnitTypes.LayoutMillimeters))
m_b.setKeepLayerSet(True)
m_b.setLayers([l for l in [l_depot, l_dem, l_hosp, l_roads, l_grid, l_mnr42] if l is not None])
m_b.zoomToExtent(ext_7)
lay2.addLayoutItem(m_b)

add_linear_scalebar(lay2, m_a, 96, 127, units_per_seg=2.0, segs_right=2, label="km")
add_linear_scalebar(lay2, m_b, 239, 127, units_per_seg=2.0, segs_right=2, label="km")
add_north_arrow(lay2, 134, 13, w=7, h=10)
add_north_arrow(lay2, 277, 13, w=7, h=10)

# Compact inset legends inside bottom-left of each frame
leg_a = QgsLayoutItemLegend(lay2)
leg_a.setLinkedMap(m_a)
leg_a.setAutoUpdateModel(False)
leg_a.setTitle("可达性时间 (h)")
leg_a.setSymbolWidth(4.0)
leg_a.setSymbolHeight(2.5)
leg_a.setStyleFont(QgsLegendStyle.Title, QFont("Microsoft YaHei", 7, QFont.Bold))
leg_a.setStyleFont(QgsLegendStyle.Subgroup, QFont("Microsoft YaHei", 6))
leg_a.setStyleFont(QgsLegendStyle.SymbolLabel, QFont("Microsoft YaHei", 6))
rg_a = leg_a.model().rootGroup()
for node in list(rg_a.children()):
    if hasattr(node, "layer") and node.layer() is not None:
        nm = node.layer().name()
        if nm != "study_hosp_access_50m":
            rg_a.removeChildNode(node)
        else:
            node.setUseLayerName(False)
            node.setName("")
            leg_a.model().refreshLayerLegend(node)
leg_a.updateLegend()
leg_a.setBackgroundEnabled(True)
leg_a.setBackgroundColor(QColor(255, 255, 255, 235))
leg_a.setFrameEnabled(True)
leg_a.setFrameStrokeWidth(QgsLayoutMeasurement(0.2, QgsUnitTypes.LayoutMillimeters))
leg_a.attemptMove(QgsLayoutPoint(12, 98, QgsUnitTypes.LayoutMillimeters))
leg_a.attemptResize(QgsLayoutSize(38, 38, QgsUnitTypes.LayoutMillimeters))
lay2.addLayoutItem(leg_a)

leg_b = QgsLayoutItemLegend(lay2)
leg_b.setLinkedMap(m_b)
leg_b.setAutoUpdateModel(False)
leg_b.setTitle("紧迫性等级")
leg_b.setSymbolWidth(4.0)
leg_b.setSymbolHeight(2.5)
leg_b.setStyleFont(QgsLegendStyle.Title, QFont("Microsoft YaHei", 7, QFont.Bold))
leg_b.setStyleFont(QgsLegendStyle.Subgroup, QFont("Microsoft YaHei", 6))
leg_b.setStyleFont(QgsLegendStyle.SymbolLabel, QFont("Microsoft YaHei", 6))
rg_b = leg_b.model().rootGroup()
for node in list(rg_b.children()):
    if hasattr(node, "layer") and node.layer() is not None:
        nm = node.layer().name()
        if nm != "study_grid_500m":
            rg_b.removeChildNode(node)
        else:
            node.setUseLayerName(False)
            node.setName("")
leg_b.setBackgroundEnabled(True)
leg_b.setBackgroundColor(QColor(255, 255, 255, 235))
leg_b.setFrameEnabled(True)
leg_b.setFrameStrokeWidth(QgsLayoutMeasurement(0.2, QgsUnitTypes.LayoutMillimeters))
leg_b.attemptMove(QgsLayoutPoint(155, 104, QgsUnitTypes.LayoutMillimeters))
leg_b.attemptResize(QgsLayoutSize(34, 32, QgsUnitTypes.LayoutMillimeters))
lay2.addLayoutItem(leg_b)

cap_a = QgsLayoutItemLabel(lay2)
cap_a.setText("(a) 公立医院可达性分析结果")
cap_a.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
cap_a.setHAlign(Qt.AlignHCenter)
cap_a.attemptMove(QgsLayoutPoint(10, 140, QgsUnitTypes.LayoutMillimeters))
cap_a.attemptResize(QgsLayoutSize(134, 7, QgsUnitTypes.LayoutMillimeters))
lay2.addLayoutItem(cap_a)

cap_b = QgsLayoutItemLabel(lay2)
cap_b.setText("(b) 应急医疗物资需求紧迫性等级")
cap_b.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
cap_b.setHAlign(Qt.AlignHCenter)
cap_b.attemptMove(QgsLayoutPoint(153, 140, QgsUnitTypes.LayoutMillimeters))
cap_b.attemptResize(QgsLayoutSize(134, 7, QgsUnitTypes.LayoutMillimeters))
lay2.addLayoutItem(cap_b)

note2 = QgsLayoutItemLabel(lay2)
note2.setText("注：该图基于自然资源部标准地图服务网站（http://bzdt.ch.mnr.gov.cn/index.html）下载的审图号为 GS(2019)4342 号的标准地图制作，底图边界完全无修改；比例尺均为线划比例尺。")
note2.setFont(QFont("Microsoft YaHei", 8))
note2.attemptMove(QgsLayoutPoint(10, 150, QgsUnitTypes.LayoutMillimeters))
note2.attemptResize(QgsLayoutSize(277, 11, QgsUnitTypes.LayoutMillimeters))
lay2.addLayoutItem(note2)

lay2.refresh()
out_fig3 = r"D:\workspace\GIS_HONGKONG\study_mnr_fig3_access_urgency.png"
exp2 = QgsLayoutExporter(lay2)
res2 = exp2.exportToImage(out_fig3, settings)
print("Export Fig3 result:", res2, out_fig3)

# Also zoom main canvas & save project
from qgis.utils import iface
if iface is not None:
    iface.mapCanvas().setExtent(QgsRectangle(823500, 814800, 846000, 834800))
    iface.mapCanvas().refresh()
proj.write()
print("Saved study_2020.qgz cleanly!")

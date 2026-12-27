#!/usr/bin/env python3
"""
Create the AIDA flight scene USD — Cessna 172 + realistic environment.

Generates a ready-to-fly scene with HDRI sky, improved terrain,
runways at both SN65 and KHUT, and proper lighting that the aida.flight
extension drives when the timeline plays.

Output: assets/environments/flight_scene.usd (next to this script)

Usage:
    python create_flight_scene.py
"""

import math
import os
from pathlib import Path
from pxr import (
    Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt, Kind
)

# SN65 (Lake Waltanna) geographic coordinates — georeference origin
# Computed from KHUT (38.0654°N, 97.8606°W) minus sim offset (69882ft W, 173228ft N)
SN65_LAT = 37.59    # degrees N
SN65_LON = -98.10   # degrees W
SN65_HEIGHT_M = 441.0  # ~1448 ft MSL, meters above WGS84 ellipsoid


def _create_runway(stage, name, origin_x, origin_z, heading_deg,
                   rwy_len, rwy_wid, stripe_mat, rwy_mat, apron_mat):
    """Build a runway with centerline dashes, threshold markings, edge lines, and apron.

    Args:
        stage: USD stage
        name: Runway identifier (e.g. 'SN65', 'KHUT')
        origin_x: Runway threshold X in USD coords (east)
        origin_z: Runway threshold Z in USD coords (-north)
        heading_deg: Runway heading in degrees (true north CW)
        rwy_len: Runway length in feet
        rwy_wid: Runway width in feet
        stripe_mat: Shared white stripe material
        rwy_mat: Shared runway asphalt material
        apron_mat: Shared apron concrete material
    """
    rwy_hdg = math.radians(heading_deg)
    s, c = math.sin(rwy_hdg), math.cos(rwy_hdg)
    # Along-runway unit vector in USD Y-up (heading from north CW)
    ax, az = s, -c
    # Perpendicular (90 deg right)
    px, pz = c, s
    hw = rwy_wid / 2

    # Main runway surface
    runway = UsdGeom.Mesh.Define(stage, f'/World/Runway_{name}')
    p0 = Gf.Vec3f(origin_x - hw * px,               0.1, origin_z - hw * pz)
    p1 = Gf.Vec3f(origin_x + hw * px,               0.1, origin_z + hw * pz)
    p2 = Gf.Vec3f(origin_x + hw * px + rwy_len * ax, 0.1, origin_z + hw * pz + rwy_len * az)
    p3 = Gf.Vec3f(origin_x - hw * px + rwy_len * ax, 0.1, origin_z - hw * pz + rwy_len * az)
    runway.CreatePointsAttr(Vt.Vec3fArray([p0, p1, p2, p3]))
    runway.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    runway.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    runway.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
    runway.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    runway.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(runway.GetPrim())
    UsdShade.MaterialBindingAPI(runway.GetPrim()).Bind(rwy_mat)

    # Runway markings scope
    markings_scope = UsdGeom.Scope.Define(stage, f'/World/Markings_{name}')

    # Centerline — dashed white stripe
    cl_wid = 1.5
    dash_len = 120.0
    gap_len = 80.0
    offset = 200.0
    dash_idx = 0
    while offset + dash_len < rwy_len - 200.0:
        d0 = offset
        d1 = offset + dash_len
        hcl = cl_wid / 2
        dp0 = Gf.Vec3f(origin_x - hcl * px + d0 * ax, 0.15, origin_z - hcl * pz + d0 * az)
        dp1 = Gf.Vec3f(origin_x + hcl * px + d0 * ax, 0.15, origin_z + hcl * pz + d0 * az)
        dp2 = Gf.Vec3f(origin_x + hcl * px + d1 * ax, 0.15, origin_z + hcl * pz + d1 * az)
        dp3 = Gf.Vec3f(origin_x - hcl * px + d1 * ax, 0.15, origin_z - hcl * pz + d1 * az)

        dash = UsdGeom.Mesh.Define(stage, f'/World/Markings_{name}/CL_{dash_idx}')
        dash.CreatePointsAttr(Vt.Vec3fArray([dp0, dp1, dp2, dp3]))
        dash.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        dash.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        dash.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
        dash.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        dash.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(dash.GetPrim())
        UsdShade.MaterialBindingAPI(dash.GetPrim()).Bind(stripe_mat)
        offset += dash_len + gap_len
        dash_idx += 1

    # Threshold markings — solid white bars at each end
    for end_offset in [50.0, rwy_len - 80.0]:
        for bar_i in range(4):
            bx = (bar_i - 1.5) * 8.0
            bar_len = 30.0
            bar_wid = 3.0
            hbw = bar_wid / 2
            cx_off = bx * px
            cz_off = bx * pz
            bp0 = Gf.Vec3f(origin_x + cx_off - hbw * px + end_offset * ax, 0.15,
                            origin_z + cz_off - hbw * pz + end_offset * az)
            bp1 = Gf.Vec3f(origin_x + cx_off + hbw * px + end_offset * ax, 0.15,
                            origin_z + cz_off + hbw * pz + end_offset * az)
            bp2 = Gf.Vec3f(origin_x + cx_off + hbw * px + (end_offset + bar_len) * ax, 0.15,
                            origin_z + cz_off + hbw * pz + (end_offset + bar_len) * az)
            bp3 = Gf.Vec3f(origin_x + cx_off - hbw * px + (end_offset + bar_len) * ax, 0.15,
                            origin_z + cz_off - hbw * pz + (end_offset + bar_len) * az)

            suffix = 'near' if end_offset < rwy_len / 2 else 'far'
            bar = UsdGeom.Mesh.Define(
                stage, f'/World/Markings_{name}/Thresh_{suffix}_{bar_i}')
            bar.CreatePointsAttr(Vt.Vec3fArray([bp0, bp1, bp2, bp3]))
            bar.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
            bar.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
            bar.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
            bar.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            bar.CreateSubdivisionSchemeAttr('none')
            UsdShade.MaterialBindingAPI.Apply(bar.GetPrim())
            UsdShade.MaterialBindingAPI(bar.GetPrim()).Bind(stripe_mat)

    # Runway edge lines
    for side in [-1, 1]:
        edge_offset = side * (hw - 1.5)
        ep0 = Gf.Vec3f(origin_x + edge_offset * px,             0.15,
                        origin_z + edge_offset * pz)
        ep1 = Gf.Vec3f(origin_x + edge_offset * px + 1.0 * px,  0.15,
                        origin_z + edge_offset * pz + 1.0 * pz)
        ep2 = Gf.Vec3f(origin_x + edge_offset * px + 1.0 * px + rwy_len * ax, 0.15,
                        origin_z + edge_offset * pz + 1.0 * pz + rwy_len * az)
        ep3 = Gf.Vec3f(origin_x + edge_offset * px + rwy_len * ax, 0.15,
                        origin_z + edge_offset * pz + rwy_len * az)

        side_name = 'L' if side == -1 else 'R'
        edge = UsdGeom.Mesh.Define(
            stage, f'/World/Markings_{name}/Edge_{side_name}')
        edge.CreatePointsAttr(Vt.Vec3fArray([ep0, ep1, ep2, ep3]))
        edge.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        edge.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        edge.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
        edge.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        edge.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(edge.GetPrim())
        UsdShade.MaterialBindingAPI(edge.GetPrim()).Bind(stripe_mat)

    # Taxiway apron at threshold
    apron = UsdGeom.Mesh.Define(stage, f'/World/Apron_{name}')
    apron_size = 100.0
    apron.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(origin_x - hw * px - apron_size * ax, 0.05,
                  origin_z - hw * pz - apron_size * az),
        Gf.Vec3f(origin_x + hw * px - apron_size * ax, 0.05,
                  origin_z + hw * pz - apron_size * az),
        Gf.Vec3f(origin_x + hw * px,                   0.05,
                  origin_z + hw * pz),
        Gf.Vec3f(origin_x - hw * px,                   0.05,
                  origin_z - hw * pz),
    ]))
    apron.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    apron.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    apron.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
    apron.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    apron.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(apron.GetPrim())
    UsdShade.MaterialBindingAPI(apron.GetPrim()).Bind(apron_mat)

    print(f"  Runway {name}: {rwy_len:.0f} x {rwy_wid:.0f} ft, hdg {heading_deg:.0f} deg"
          f" at ({origin_x:.0f}, {origin_z:.0f})")


def _add_cesium_terrain(stage, ion_token: str = ""):
    """Add Cesium for Omniverse prims to stream real-world terrain.

    Creates the USD prim hierarchy that the cesium.omniverse extension
    interprets at runtime.  When run standalone (no Cesium plugin loaded),
    the typed prim names are preserved in the .usd file and recognized
    when Kit starts with the extension enabled.

    Args:
        stage: USD stage
        ion_token: Cesium ion access token (blank = set via UI at runtime)
    """
    # --- CesiumData — stage-level config ---
    cesium_data = stage.DefinePrim('/Cesium', 'CesiumDataPrim')
    cesium_data.CreateRelationship('cesium:selectedIonServer').SetTargets(
        [Sdf.Path('/CesiumServers/IonOfficial')]
    )

    # --- Ion Server ---
    stage.DefinePrim('/CesiumServers', 'Scope')
    ion_server = stage.DefinePrim('/CesiumServers/IonOfficial', 'CesiumIonServerPrim')
    ion_server.CreateAttribute('cesium:displayName', Sdf.ValueTypeNames.String).Set(
        'ion.cesium.com')
    ion_server.CreateAttribute('cesium:ionServerUrl', Sdf.ValueTypeNames.String).Set(
        'https://ion.cesium.com/')
    ion_server.CreateAttribute('cesium:ionServerApiUrl', Sdf.ValueTypeNames.String).Set(
        'https://api.cesium.com/')
    ion_server.CreateAttribute('cesium:ionServerApplicationId', Sdf.ValueTypeNames.Int64).Set(413)
    ion_server.CreateAttribute(
        'cesium:projectDefaultIonAccessToken', Sdf.ValueTypeNames.String
    ).Set(ion_token)

    # --- CesiumGeoreference — center on SN65 (our sim origin) ---
    georef = stage.DefinePrim('/CesiumGeoreference', 'CesiumGeoreferencePrim')
    georef.CreateAttribute(
        'cesium:georeferenceOrigin:latitude', Sdf.ValueTypeNames.Double).Set(SN65_LAT)
    georef.CreateAttribute(
        'cesium:georeferenceOrigin:longitude', Sdf.ValueTypeNames.Double).Set(SN65_LON)
    georef.CreateAttribute(
        'cesium:georeferenceOrigin:height', Sdf.ValueTypeNames.Double).Set(SN65_HEIGHT_M)

    # --- Cesium World Terrain (ion asset 1) ---
    terrain = stage.DefinePrim('/Cesium_World_Terrain', 'CesiumTilesetPrim')
    terrain.CreateAttribute(
        'cesium:sourceType', Sdf.ValueTypeNames.Token).Set('ion')
    terrain.CreateAttribute(
        'cesium:ionAssetId', Sdf.ValueTypeNames.Int64).Set(1)
    terrain.CreateAttribute(
        'cesium:ionAccessToken', Sdf.ValueTypeNames.String).Set('')
    terrain.CreateAttribute(
        'cesium:maximumScreenSpaceError', Sdf.ValueTypeNames.Float).Set(8.0)
    terrain.CreateRelationship('cesium:georeferenceBinding').SetTargets(
        [Sdf.Path('/CesiumGeoreference')])
    terrain.CreateRelationship('cesium:ionServerBinding').SetTargets(
        [Sdf.Path('/CesiumServers/IonOfficial')])

    # --- Bing Maps Aerial imagery overlay on terrain ---
    bing = stage.DefinePrim(
        '/Cesium_World_Terrain/Bing_Maps_Aerial', 'CesiumIonRasterOverlayPrim')
    bing.CreateAttribute(
        'cesium:ionAssetId', Sdf.ValueTypeNames.Int64).Set(2)
    bing.CreateAttribute(
        'cesium:ionAccessToken', Sdf.ValueTypeNames.String).Set('')
    bing.CreateRelationship('cesium:ionServerBinding').SetTargets(
        [Sdf.Path('/CesiumServers/IonOfficial')])
    terrain.CreateRelationship('cesium:rasterOverlayBinding').SetTargets(
        [Sdf.Path('/Cesium_World_Terrain/Bing_Maps_Aerial')])

    print(f"  Cesium: Georeference at {SN65_LAT:.2f}N, {abs(SN65_LON):.2f}W (SN65)")
    print(f"  Cesium: World Terrain (ion:1) + Bing Maps Aerial (ion:2)")
    if not ion_token:
        print(f"  Cesium: WARNING — No ion token set. Set CESIUM_ION_TOKEN env var or enter via Cesium UI.")


def create_scene(output_path: Path, aircraft_usd: Path, hdri_path: Path,
                  terrain_texture: Path = None):
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.3048)  # Stage units = feet

    # Root Xform
    root = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(root.GetPrim())

    # ---------------------------------------------------------------
    # Aircraft — reference the Cessna172 USD asset
    # ---------------------------------------------------------------
    aircraft_xform = UsdGeom.Xform.Define(stage, '/World/Cessna172')
    aircraft_xform.GetPrim().GetReferences().AddReference(
        str(aircraft_usd.resolve()), '/Cessna172'
    )
    aircraft_xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))

    # ---------------------------------------------------------------
    # Ground plane — large quad representing flat Kansas terrain
    # ---------------------------------------------------------------
    ground = UsdGeom.Mesh.Define(stage, '/World/Ground')
    half = 600000.0  # ~100nm in feet
    ground.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(-half, 0, -half),
        Gf.Vec3f( half, 0, -half),
        Gf.Vec3f( half, 0,  half),
        Gf.Vec3f(-half, 0,  half),
    ]))
    ground.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    ground.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    ground.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 1, 0)] * 4))
    ground.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    tile_count = 3.0
    primvars_api = UsdGeom.PrimvarsAPI(ground)
    st_primvar = primvars_api.CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st_primvar.Set(Vt.Vec2fArray([
        Gf.Vec2f(0, 0), Gf.Vec2f(tile_count, 0),
        Gf.Vec2f(tile_count, tile_count), Gf.Vec2f(0, tile_count),
    ]))
    ground.CreateSubdivisionSchemeAttr('none')

    # Ground material — textured Kansas farmland
    ground_mat = UsdShade.Material.Define(stage, '/World/Materials/Ground')
    ground_shader = UsdShade.Shader.Define(stage, '/World/Materials/Ground/Shader')
    ground_shader.CreateIdAttr('UsdPreviewSurface')
    ground_shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.95)
    ground_shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)

    if terrain_texture and terrain_texture.exists():
        tex_reader = UsdShade.Shader.Define(
            stage, '/World/Materials/Ground/TerrainTexture')
        tex_reader.CreateIdAttr('UsdUVTexture')
        tex_reader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(
            str(terrain_texture.resolve()))
        tex_reader.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        tex_reader.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        tex_reader.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)

        st_reader = UsdShade.Shader.Define(
            stage, '/World/Materials/Ground/STReader')
        st_reader.CreateIdAttr('UsdPrimvarReader_float2')
        st_reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        st_reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)

        tex_reader.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(
            st_reader.ConnectableAPI(), 'result')
        ground_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex_reader.ConnectableAPI(), 'rgb')
    else:
        ground_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.28, 0.35, 0.15))

    ground_mat.CreateSurfaceOutput().ConnectToSource(
        ground_shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim())
    UsdShade.MaterialBindingAPI(ground.GetPrim()).Bind(ground_mat)

    # ---------------------------------------------------------------
    # Shared materials for runways
    # ---------------------------------------------------------------
    rwy_mat = UsdShade.Material.Define(stage, '/World/Materials/Runway')
    rwy_shader = UsdShade.Shader.Define(stage, '/World/Materials/Runway/Shader')
    rwy_shader.CreateIdAttr('UsdPreviewSurface')
    rwy_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.22, 0.22, 0.24))
    rwy_shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.85)
    rwy_shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    rwy_mat.CreateSurfaceOutput().ConnectToSource(
        rwy_shader.ConnectableAPI(), 'surface')

    stripe_mat = UsdShade.Material.Define(stage, '/World/Materials/Stripe')
    stripe_shader = UsdShade.Shader.Define(stage, '/World/Materials/Stripe/Shader')
    stripe_shader.CreateIdAttr('UsdPreviewSurface')
    stripe_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.9, 0.9, 0.85))
    stripe_shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.7)
    stripe_mat.CreateSurfaceOutput().ConnectToSource(
        stripe_shader.ConnectableAPI(), 'surface')

    apron_mat = UsdShade.Material.Define(stage, '/World/Materials/Apron')
    apron_shader = UsdShade.Shader.Define(stage, '/World/Materials/Apron/Shader')
    apron_shader.CreateIdAttr('UsdPreviewSurface')
    apron_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.35, 0.34, 0.32))
    apron_shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.9)
    apron_mat.CreateSurfaceOutput().ConnectToSource(
        apron_shader.ConnectableAPI(), 'surface')

    # ---------------------------------------------------------------
    # Runways
    # ---------------------------------------------------------------
    # SN65 — Lake Waltanna (origin): 3,000 x 60 ft, heading 004
    # Position: sim (0, 0) -> USD (0, 0)
    _create_runway(stage, 'SN65',
                   origin_x=0.0, origin_z=0.0,
                   heading_deg=4.0,
                   rwy_len=3000.0, rwy_wid=60.0,
                   stripe_mat=stripe_mat, rwy_mat=rwy_mat, apron_mat=apron_mat)

    # KHUT — Hutchinson Regional (destination): 7,004 x 100 ft, heading 314
    # Sim coords: x_east=-69882, y_north=173228 — ~35nm NW of SN65
    # USD Y-up: X=east=-69882, Z=-north=-173228
    _create_runway(stage, 'KHUT',
                   origin_x=-69882.0, origin_z=-173228.0,
                   heading_deg=314.0,
                   rwy_len=7004.0, rwy_wid=100.0,
                   stripe_mat=stripe_mat, rwy_mat=rwy_mat, apron_mat=apron_mat)

    # ---------------------------------------------------------------
    # Lighting — HDRI dome (sky) + distant sun
    # ---------------------------------------------------------------
    dome = UsdLux.DomeLight.Define(stage, '/World/Lights/Sky')
    dome.CreateIntensityAttr(1500.0)
    if hdri_path.exists():
        dome.CreateTextureFileAttr(str(hdri_path.resolve()))
    else:
        dome.CreateColorAttr(Gf.Vec3f(0.53, 0.69, 0.94))
    dome_xform = UsdGeom.Xformable(dome.GetPrim())
    dome_xform.AddRotateYOp().Set(135.0)

    sun = UsdLux.DistantLight.Define(stage, '/World/Lights/Sun')
    sun.CreateIntensityAttr(4000.0)
    sun.CreateAngleAttr(0.53)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
    sun_xform = UsdGeom.Xformable(sun.GetPrim())
    sun_xform.AddRotateXYZOp().Set(Gf.Vec3f(-55.0, 145.0, 0.0))

    fill = UsdLux.DistantLight.Define(stage, '/World/Lights/Fill')
    fill.CreateIntensityAttr(800.0)
    fill.CreateAngleAttr(3.0)
    fill.CreateColorAttr(Gf.Vec3f(0.7, 0.8, 1.0))
    fill_xform = UsdGeom.Xformable(fill.GetPrim())
    fill_xform.AddRotateXYZOp().Set(Gf.Vec3f(-30.0, -45.0, 0.0))

    # ---------------------------------------------------------------
    # Camera — chase camera behind and above the aircraft
    # ---------------------------------------------------------------
    cam = UsdGeom.Camera.Define(stage, '/World/Camera/FlightCam')
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(1.0, 5000000.0))
    cam_xform = UsdGeom.Xformable(cam.GetPrim())
    cam_xform.AddTranslateOp().Set(Gf.Vec3d(0, 30, 80))
    cam_xform.AddRotateXYZOp().Set(Gf.Vec3f(-15, 0, 0))

    # ---------------------------------------------------------------
    # Cesium — real-world 3D terrain streaming
    # ---------------------------------------------------------------
    ion_token = os.environ.get('CESIUM_ION_TOKEN', '')
    _add_cesium_terrain(stage, ion_token)

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------
    stage.Save()
    print(f"Flight scene saved to: {output_path}")
    print(f"  Aircraft:  /World/Cessna172 (ref to {aircraft_usd.name})")
    print(f"  Ground:    /World/Ground (600k x 600k ft, prairie material)")
    print(f"  Terrain:   Cesium World Terrain + Bing Maps Aerial")
    print(f"  Sky:       HDRI dome ({hdri_path.name})")
    print(f"  Camera:    /World/Camera/FlightCam (24mm, chase)")


if __name__ == '__main__':
    env_dir = Path(__file__).resolve().parent
    output = env_dir / 'flight_scene.usd'
    aircraft = env_dir.parent / 'aircraft' / 'Cessna172.usd'
    hdri = env_dir / 'partly_cloudy.hdr'
    terrain = env_dir / 'kansas_terrain.png'
    create_scene(output, aircraft, hdri, terrain)

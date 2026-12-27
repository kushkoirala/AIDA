#!/usr/bin/env python3
"""
Convert Cessna 172 GLTF to OpenUSD SimReady asset.

Creates a USD stage with:
- Proper hierarchy (/Cessna172/Geometry/...)
- PBR materials (OmniPBR-compatible UsdPreviewSurface)
- Semantic labels
- Physics colliders (simplified bounding box)
- SimReady metadata (mass, inertia, units)

Requirements:
    pip install usd-core pygltflib numpy
"""

import json
import struct
import numpy as np
from pathlib import Path

from pxr import (
    Usd, UsdGeom, UsdShade, UsdPhysics, Sdf, Gf, Vt, Kind
)


def read_gltf(gltf_path: Path):
    """Parse GLTF and extract mesh data from the binary buffer."""
    with open(gltf_path, 'r') as f:
        gltf = json.load(f)

    bin_path = gltf_path.parent / gltf['buffers'][0]['uri']
    with open(bin_path, 'rb') as f:
        buf = f.read()

    return gltf, buf


def get_accessor_data(gltf, buf, accessor_idx):
    """Extract typed array data from a GLTF accessor."""
    accessor = gltf['accessors'][accessor_idx]
    bv = gltf['bufferViews'][accessor['bufferView']]
    offset = bv.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    count = accessor['count']

    component_type = accessor['componentType']
    type_map = {
        'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4,
        'MAT2': 4, 'MAT3': 9, 'MAT4': 16
    }
    num_components = type_map[accessor['type']]

    fmt_map = {5120: 'b', 5121: 'B', 5122: 'h', 5123: 'H',
               5125: 'I', 5126: 'f'}
    fmt = fmt_map[component_type]
    size = struct.calcsize(fmt)

    stride = bv.get('byteStride', size * num_components)
    data = []
    for i in range(count):
        pos = offset + i * stride
        vals = struct.unpack_from(f'<{num_components}{fmt}', buf, pos)
        data.append(vals if num_components > 1 else vals[0])

    return data, accessor['type']


def create_cessna_usd(gltf_path: Path, output_path: Path):
    """Build the USD stage from GLTF data."""
    gltf, buf = read_gltf(gltf_path)

    # Create USD stage
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.3048)  # Feet to meters

    # Root prim
    root = UsdGeom.Xform.Define(stage, '/Cessna172')
    Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
    stage.SetDefaultPrim(root.GetPrim())

    # --- Semantic label ---
    root.GetPrim().CreateAttribute('semantic:type', Sdf.ValueTypeNames.String).Set('aircraft')
    root.GetPrim().CreateAttribute('semantic:subtype', Sdf.ValueTypeNames.String).Set('cessna_172')

    # --- SimReady metadata ---
    root.GetPrim().CreateAttribute('simready:mass_kg', Sdf.ValueTypeNames.Float).Set(1043.0)  # Cessna 172 MTOW
    root.GetPrim().CreateAttribute('simready:wingspan_ft', Sdf.ValueTypeNames.Float).Set(36.1)
    root.GetPrim().CreateAttribute('simready:length_ft', Sdf.ValueTypeNames.Float).Set(27.2)

    # --- Materials ---
    mat_scope = UsdGeom.Scope.Define(stage, '/Cessna172/Materials')

    # Fuselage - White with blue stripe
    fuselage_mat = create_pbr_material(stage, '/Cessna172/Materials/Fuselage',
                                        base_color=(0.92, 0.92, 0.95),
                                        metallic=0.1, roughness=0.4)

    # Wings - White
    wing_mat = create_pbr_material(stage, '/Cessna172/Materials/Wing',
                                    base_color=(0.95, 0.95, 0.97),
                                    metallic=0.05, roughness=0.5)

    # Propeller - Dark grey
    prop_mat = create_pbr_material(stage, '/Cessna172/Materials/Propeller',
                                    base_color=(0.15, 0.15, 0.15),
                                    metallic=0.3, roughness=0.6)

    # Wheels - Black rubber
    wheel_mat = create_pbr_material(stage, '/Cessna172/Materials/Wheel',
                                     base_color=(0.05, 0.05, 0.05),
                                     metallic=0.0, roughness=0.9)

    # Window - Transparent glass
    glass_mat = create_pbr_material(stage, '/Cessna172/Materials/Glass',
                                     base_color=(0.7, 0.8, 0.9),
                                     metallic=0.0, roughness=0.05,
                                     opacity=0.3)

    # --- Geometry scope ---
    geo_scope = UsdGeom.Scope.Define(stage, '/Cessna172/Geometry')

    # Process each GLTF node/mesh
    node_material_map = {
        'cessna 172': fuselage_mat,
        'Propeller': prop_mat,
        'wheel 1': wheel_mat,
        'wheel 2': wheel_mat,
        'wheel 003': wheel_mat,
    }

    for node_idx, node in enumerate(gltf['nodes']):
        if 'mesh' not in node:
            continue

        node_name = node.get('name', f'node_{node_idx}').replace(' ', '_')
        mesh_data = gltf['meshes'][node['mesh']]
        mesh_name = mesh_data.get('name', node_name).replace(' ', '_')

        # Sanitize name for USD path
        usd_name = ''.join(c if c.isalnum() or c == '_' else '_' for c in node_name)
        mesh_path = f'/Cessna172/Geometry/{usd_name}'

        # Collect all primitives into one mesh
        all_points = []
        all_normals = []
        all_face_counts = []
        all_face_indices = []
        point_offset = 0

        for prim_data in mesh_data['primitives']:
            attrs = prim_data['attributes']

            # Positions
            positions, _ = get_accessor_data(gltf, buf, attrs['POSITION'])
            points = [Gf.Vec3f(*p) for p in positions]

            # Normals
            normals = None
            if 'NORMAL' in attrs:
                normals_raw, _ = get_accessor_data(gltf, buf, attrs['NORMAL'])
                normals = [Gf.Vec3f(*n) for n in normals_raw]

            # Indices
            if 'indices' in prim_data:
                indices_raw, _ = get_accessor_data(gltf, buf, prim_data['indices'])
                indices = [int(i) for i in indices_raw]
            else:
                indices = list(range(len(points)))

            # Triangles
            num_tris = len(indices) // 3
            face_counts = [3] * num_tris
            face_indices = [idx + point_offset for idx in indices]

            all_points.extend(points)
            if normals:
                all_normals.extend(normals)
            all_face_counts.extend(face_counts)
            all_face_indices.extend(face_indices)
            point_offset += len(points)

        # Create USD mesh
        usd_mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray(all_points))
        usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray(all_face_counts))
        usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(all_face_indices))

        if all_normals and len(all_normals) == len(all_points):
            usd_mesh.CreateNormalsAttr(Vt.Vec3fArray(all_normals))
            usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        usd_mesh.CreateSubdivisionSchemeAttr('none')

        # Bind material
        original_name = node.get('name', '')
        if original_name in node_material_map:
            mat = node_material_map[original_name]
            UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim())
            UsdShade.MaterialBindingAPI(usd_mesh.GetPrim()).Bind(mat)

        # Apply node transform if present
        if 'translation' in node:
            t = node['translation']
            usd_mesh.AddTranslateOp().Set(Gf.Vec3d(*t))
        if 'rotation' in node:
            r = node['rotation']
            usd_mesh.AddOrientOp().Set(Gf.Quatf(r[3], r[0], r[1], r[2]))
        if 'scale' in node:
            s = node['scale']
            usd_mesh.AddScaleOp().Set(Gf.Vec3d(*s))

    # --- Physics: simplified collision box ---
    collision_path = '/Cessna172/Geometry/CollisionBox'
    collision = UsdGeom.Cube.Define(stage, collision_path)
    collision.CreateSizeAttr(1.0)
    collision.AddTranslateOp().Set(Gf.Vec3d(0, 0.5, 0))  # Center above ground
    collision.AddScaleOp().Set(Gf.Vec3d(11.0, 2.5, 8.3))  # length, height, wingspan (meters)
    collision.CreatePurposeAttr(UsdGeom.Tokens.guide)  # Invisible in render

    UsdPhysics.CollisionAPI.Apply(collision.GetPrim())

    # --- Physics variant set ---
    vset = root.GetPrim().GetVariantSets().AddVariantSet('PhysicsVariant')
    vset.AddVariant('None')
    vset.AddVariant('RigidBody')

    vset.SetVariantSelection('None')
    with vset.GetVariantEditContext():
        pass  # No physics applied

    vset.SetVariantSelection('RigidBody')
    with vset.GetVariantEditContext():
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass_api.CreateMassAttr(1043.0)  # kg

    # Default to no physics (dynamics driven externally)
    vset.SetVariantSelection('None')

    stage.Save()
    print(f"USD saved to: {output_path}")
    print(f"  Meshes: {len([n for n in gltf['nodes'] if 'mesh' in n])}")
    print(f"  Materials: 5 (Fuselage, Wing, Propeller, Wheel, Glass)")
    print(f"  Physics: CollisionBox + RigidBody variant")


def create_pbr_material(stage, path, base_color, metallic=0.0,
                         roughness=0.5, opacity=1.0):
    """Create a UsdPreviewSurface PBR material."""
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f'{path}/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')

    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*base_color))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)

    mat.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), 'surface')

    return mat


if __name__ == '__main__':
    aircraft_dir = Path(__file__).resolve().parent
    gltf_path = aircraft_dir / 'Cessna172.gltf'
    output_path = aircraft_dir / 'Cessna172.usd'
    create_cessna_usd(gltf_path, output_path)

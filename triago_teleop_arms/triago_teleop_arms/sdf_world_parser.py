"""
SDF World Parser - Utility module for extracting model information from
Gazebo SDF .world files.

Parses all <model> elements in the world, extracting collision geometry,
static flags, and material names. Skips environment models (ground_plane, sun),
include-only models, and visual-only models (no collision geometry).
"""

import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional


# Models to skip (environment infrastructure, not objects of interest)
_SKIP_MODEL_NAMES = {'ground_plane', 'sun'}

# Supported geometry shape types
_SUPPORTED_SHAPES = {'cylinder', 'box', 'sphere'}


def _parse_static(model_element: ET.Element) -> bool:
    """Extract the <static> flag from a model element. Defaults to False."""
    static_elem = model_element.find('static')
    if static_elem is not None and static_elem.text is not None:
        return static_elem.text.strip().lower() == 'true'
    return False


def _parse_cylinder_dimensions(geom_element: ET.Element) -> Optional[Dict[str, float]]:
    """Extract radius and length from a <cylinder> geometry element."""
    cyl = geom_element.find('cylinder')
    if cyl is None:
        return None
    radius_elem = cyl.find('radius')
    length_elem = cyl.find('length')
    if radius_elem is None or length_elem is None:
        return None
    return {
        'radius': float(radius_elem.text.strip()),
        'length': float(length_elem.text.strip()),
    }


def _parse_box_dimensions(geom_element: ET.Element) -> Optional[Dict[str, float]]:
    """Extract x, y, z dimensions from a <box><size> geometry element."""
    box = geom_element.find('box')
    if box is None:
        return None
    size_elem = box.find('size')
    if size_elem is None:
        return None
    parts = size_elem.text.strip().split()
    if len(parts) != 3:
        return None
    return {
        'x': float(parts[0]),
        'y': float(parts[1]),
        'z': float(parts[2]),
    }


def _parse_sphere_dimensions(geom_element: ET.Element) -> Optional[Dict[str, float]]:
    """Extract radius from a <sphere> geometry element."""
    sphere = geom_element.find('sphere')
    if sphere is None:
        return None
    radius_elem = sphere.find('radius')
    if radius_elem is None:
        return None
    return {
        'radius': float(radius_elem.text.strip()),
    }


def _extract_shape_and_dimensions(geometry_element: ET.Element):
    """
    Determine shape type and extract dimensions from a <geometry> element.

    Returns:
        Tuple of (shape_type: str, dimensions: dict) or (None, None) if
        the geometry is not a supported shape.
    """
    for shape in _SUPPORTED_SHAPES:
        if geometry_element.find(shape) is not None:
            if shape == 'cylinder':
                dims = _parse_cylinder_dimensions(geometry_element)
            elif shape == 'box':
                dims = _parse_box_dimensions(geometry_element)
            elif shape == 'sphere':
                dims = _parse_sphere_dimensions(geometry_element)
            else:
                dims = None

            if dims is not None:
                return shape, dims
    return None, None


def _extract_material_name(link_element: ET.Element) -> Optional[str]:
    """
    Extract the material name from the first <visual><material><script><name>
    element in a link. Returns just the part after 'Gazebo/' if that prefix
    is present, otherwise returns the full name.
    """
    # Search all visual elements in the link
    for visual in link_element.iter('visual'):
        material = visual.find('material')
        if material is None:
            continue
        script = material.find('script')
        if script is None:
            continue
        name_elem = script.find('name')
        if name_elem is not None and name_elem.text:
            full_name = name_elem.text.strip()
            if full_name.startswith('Gazebo/'):
                return full_name[len('Gazebo/'):]
            return full_name
    return None


def parse_world_sdf(sdf_path: str) -> List[Dict[str, Any]]:
    """
    Parse an SDF .world file and extract model information.

    For each qualifying model, extracts:
      - model_name: the name attribute of the <model> element
      - static: boolean indicating if the model is static
      - link_name: the name attribute of the first <link> element
      - shape_type: 'cylinder', 'box', or 'sphere'
      - dimensions: dict with shape-specific dimension keys
      - material_name: the material name (portion after 'Gazebo/' if applicable)

    Skips:
      - Models named 'ground_plane' or 'sun'
      - Models that use <include> with no local <link> element
      - Models with no <collision> element (visual-only)

    Args:
        sdf_path: Path to the .world SDF file.

    Returns:
        A list of dicts, each containing model information.
    """
    tree = ET.parse(sdf_path)
    root = tree.getroot()

    models = []

    # Find the <world> element (handles both root-level and nested)
    world = root.find('world')
    if world is None:
        # Might be that root IS the world
        if root.tag == 'world':
            world = root
        else:
            return models

    for model in world.findall('model'):
        model_name = model.get('name', '')

        # Skip environment models
        if model_name in _SKIP_MODEL_NAMES:
            continue

        # Skip models that are just <include> references with no local link
        link = model.find('link')
        if link is None:
            continue

        link_name = link.get('name', '')

        # Find the first collision element in the link
        collision = link.find('collision')
        if collision is None:
            # Visual-only model (e.g. placement_area, placement_target)
            continue

        geometry = collision.find('geometry')
        if geometry is None:
            continue

        shape_type, dimensions = _extract_shape_and_dimensions(geometry)
        if shape_type is None:
            continue

        # Extract static flag
        static = _parse_static(model)

        # Extract material name from visuals
        material_name = _extract_material_name(link)

        models.append({
            'model_name': model_name,
            'static': static,
            'link_name': link_name,
            'shape_type': shape_type,
            'dimensions': dimensions,
            'material_name': material_name,
        })

    return models

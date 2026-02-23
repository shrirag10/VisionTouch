"""
YCB object loading and management for PyBullet simulation.
"""

import pybullet as p
import pybullet_data
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import os


class YCBObjectLoader:
    """
    Loader and manager for YCB objects in PyBullet.
    
    Uses PyBullet's built-in primitive shapes as stand-ins for YCB objects
    since the full YCB meshes require external downloads.
    """
    
    # Object definitions with distinct colors and shapes for better classification
    OBJECT_DEFINITIONS = {
        'mustard_bottle': {
            'class_id': 0,
            'shape': 'cylinder',
            'dimensions': [0.04, 0.18],  # radius, height - taller cylinder
            'color': [1.0, 0.85, 0.0, 1.0],  # Bright Yellow
            'mass': 0.5,
        },
        'cracker_box': {
            'class_id': 1,
            'shape': 'box',
            'dimensions': [0.18, 0.08, 0.24],  # larger box
            'color': [0.9, 0.1, 0.1, 1.0],  # Bright Red
            'mass': 0.4,
        },
        'banana': {
            'class_id': 2,
            'shape': 'capsule',
            'dimensions': [0.025, 0.14],  # radius, length - curved capsule
            'color': [0.95, 0.95, 0.2, 1.0],  # Bright Lemon Yellow
            'mass': 0.15,
        },
        'power_drill': {
            'class_id': 3,
            'shape': 'box',
            'dimensions': [0.10, 0.05, 0.20],  # elongated box
            'color': [0.1, 0.3, 0.9, 1.0],  # Bright Blue
            'mass': 0.8,
        },
        'foam_brick': {
            'class_id': 4,
            'shape': 'box',
            'dimensions': [0.10, 0.08, 0.06],  # wide flat box
            'color': [0.1, 0.85, 0.2, 1.0],  # Bright Green
            'mass': 0.05,
        },
    }
    
    # Workspace bounds for random placement — kept inside the pick table footprint
    # Pick table: x [0.3, 0.7], y [-0.3, 0.3], surface at z = 0.4
    WORKSPACE_BOUNDS = {
        'x': (0.40, 0.60),  # Narrower — visible from scan pose at (0.5, 0)
        'y': (-0.15, 0.15), # Narrower — within wrist camera FOV
        'z_table': 0.4,     # Pick-table surface height
    }

    # Place target — centre of the place table surface
    # Place table is perpendicular (long axis X), centred at (0.45, -0.55)
    PLACE_TARGET = {
        'x': 0.45,
        'y': -0.55,
        'z': 0.44,   # 4 cm above the 0.4 m table surface
    }
    
    def __init__(self):
        """Initialize the object loader."""
        self.loaded_objects: Dict[int, dict] = {}  # object_id -> info
        self._next_id = 0
    
    def _create_collision_shape(self, obj_def: dict) -> int:
        """Create collision shape based on object definition."""
        shape_type = obj_def['shape']
        dims = obj_def['dimensions']
        
        if shape_type == 'box':
            return p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=dims
            )
        elif shape_type == 'cylinder':
            return p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=dims[0],
                height=dims[1]
            )
        elif shape_type == 'capsule':
            return p.createCollisionShape(
                p.GEOM_CAPSULE,
                radius=dims[0],
                height=dims[1]
            )
        else:
            raise ValueError(f"Unknown shape type: {shape_type}")
    
    def _create_visual_shape(self, obj_def: dict) -> int:
        """Create visual shape based on object definition."""
        shape_type = obj_def['shape']
        dims = obj_def['dimensions']
        color = obj_def['color']

        # Common visual shape parameters for better color rendering
        visual_params = {
            'rgbaColor': color,
            'specularColor': [0.0, 0.0, 0.0],  # Disable specular highlights
        }

        if shape_type == 'box':
            return p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=dims,
                **visual_params
            )
        elif shape_type == 'cylinder':
            return p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=dims[0],
                length=dims[1],
                **visual_params
            )
        elif shape_type == 'capsule':
            return p.createVisualShape(
                p.GEOM_CAPSULE,
                radius=dims[0],
                length=dims[1],
                **visual_params
            )
        else:
            raise ValueError(f"Unknown shape type: {shape_type}")
    
    def load_object(
        self,
        object_name: str,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
    ) -> int:
        """
        Load an object into the simulation.
        
        Args:
            object_name: Name of the YCB object
            position: Initial position [x, y, z] (random if None)
            orientation: Initial orientation quaternion (random if None)
            
        Returns:
            PyBullet body ID of loaded object
        """
        if object_name not in self.OBJECT_DEFINITIONS:
            raise ValueError(f"Unknown object: {object_name}")
        
        obj_def = self.OBJECT_DEFINITIONS[object_name]
        
        # Random position if not specified
        if position is None:
            position = self._random_position()
        
        # Random or default orientation
        if orientation is None:
            yaw = np.random.uniform(0, 2 * np.pi)
            orientation = p.getQuaternionFromEuler([0, 0, yaw])
        
        # Create shapes
        collision_shape = self._create_collision_shape(obj_def)
        visual_shape = self._create_visual_shape(obj_def)
        
        # Create body
        body_id = p.createMultiBody(
            baseMass=obj_def['mass'],
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position,
            baseOrientation=orientation
        )

        # ── Realistic material properties ────────────────────────────────────
        p.changeDynamics(
            body_id, -1,
            lateralFriction=0.5,       # plastic / metal on wood table
            rollingFriction=0.001,
            spinningFriction=0.001,
            restitution=0.15,          # slight bounce
            linearDamping=0.04,        # light air resistance
            angularDamping=0.04,
            contactStiffness=1e5,
            contactDamping=1e3,
        )
        
        # Store info
        self.loaded_objects[body_id] = {
            'name': object_name,
            'class_id': obj_def['class_id'],
            'position': position,
            'orientation': orientation,
        }
        
        return body_id
    
    def _random_position(self) -> np.ndarray:
        """Generate random position within workspace."""
        x = np.random.uniform(*self.WORKSPACE_BOUNDS['x'])
        y = np.random.uniform(*self.WORKSPACE_BOUNDS['y'])
        z = self.WORKSPACE_BOUNDS['z_table'] + 0.05  # Slightly above table
        return np.array([x, y, z])
    
    def get_object_pose(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current pose of an object.
        
        Args:
            body_id: PyBullet body ID
            
        Returns:
            Tuple of (position, orientation)
        """
        pos, orn = p.getBasePositionAndOrientation(body_id)
        return np.array(pos), np.array(orn)
    
    def get_object_info(self, body_id: int) -> Optional[dict]:
        """Get info for a loaded object."""
        return self.loaded_objects.get(body_id)
    
    def remove_object(self, body_id: int) -> None:
        """Remove an object from simulation."""
        if body_id in self.loaded_objects:
            p.removeBody(body_id)
            del self.loaded_objects[body_id]
    
    def remove_all_objects(self) -> None:
        """Remove all loaded objects."""
        for body_id in list(self.loaded_objects.keys()):
            self.remove_object(body_id)
    
    def spawn_random_scene(self, num_objects: int = 3) -> List[int]:
        """
        Spawn a random scene with multiple objects.
        
        Args:
            num_objects: Number of objects to spawn
            
        Returns:
            List of spawned body IDs
        """
        self.remove_all_objects()
        
        object_names = list(self.OBJECT_DEFINITIONS.keys())
        selected = np.random.choice(object_names, size=min(num_objects, len(object_names)), replace=False)
        
        spawned_ids = []
        for name in selected:
            body_id = self.load_object(name)
            spawned_ids.append(body_id)
        
        # Let objects settle (240 Hz physics — need more steps)
        for _ in range(240):
            p.stepSimulation()
        
        return spawned_ids
    
    @property
    def object_names(self) -> List[str]:
        """Get list of available object names."""
        return list(self.OBJECT_DEFINITIONS.keys())
    
    @property
    def num_classes(self) -> int:
        """Get number of object classes."""
        return len(self.OBJECT_DEFINITIONS)

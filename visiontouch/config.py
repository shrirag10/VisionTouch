"""
Configuration loader for VisionTouch.
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fov: float = 60.0
    near: float = 0.01
    far: float = 5.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    offset_z: float = 0.05


@dataclass
class RobotConfig:
    home_position: List[float] = field(default_factory=lambda: [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    max_velocity: float = 0.5
    position_gain: float = 0.03


@dataclass
class PerceptionConfig:
    model: str = "facebook/dinov2-vits14"
    input_size: int = 224
    feature_dim: int = 384
    num_classes: int = 5
    checkpoint: str = "models/perception_head.pth"


@dataclass
class ServoingConfig:
    gain: float = 0.5
    convergence_threshold: float = 10.0
    max_iterations: int = 100
    target_height: float = 0.3
    velocity_limit: float = 0.1


@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 0.0001
    epochs: int = 50
    train_samples: int = 2000
    val_samples: int = 500


@dataclass
class ObjectInfo:
    name: str
    class_id: int


@dataclass
class Config:
    """Main configuration class for VisionTouch."""
    
    # Simulation
    gui: bool = True
    timestep: float = 0.001
    gravity: float = -9.81
    
    # Components
    camera: CameraConfig = field(default_factory=CameraConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    servoing: ServoingConfig = field(default_factory=ServoingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Objects
    objects: List[ObjectInfo] = field(default_factory=list)
    
    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    data_dir: Path = field(default_factory=lambda: Path("data"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    videos_dir: Path = field(default_factory=lambda: Path("videos"))
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        config = cls()
        
        # Simulation settings
        if 'simulation' in data:
            sim = data['simulation']
            config.gui = sim.get('gui', config.gui)
            config.timestep = sim.get('timestep', config.timestep)
            config.gravity = sim.get('gravity', config.gravity)
        
        # Camera settings
        if 'camera' in data:
            cam = data['camera']
            config.camera = CameraConfig(
                width=cam.get('width', 640),
                height=cam.get('height', 480),
                fov=cam.get('fov', 60.0),
                near=cam.get('near', 0.01),
                far=cam.get('far', 5.0),
                offset_x=cam.get('offset', {}).get('x', 0.0),
                offset_y=cam.get('offset', {}).get('y', 0.0),
                offset_z=cam.get('offset', {}).get('z', 0.05),
            )
        
        # Robot settings
        if 'robot' in data:
            rob = data['robot']
            config.robot = RobotConfig(
                home_position=rob.get('home_position', config.robot.home_position),
                max_velocity=rob.get('max_velocity', config.robot.max_velocity),
                position_gain=rob.get('position_gain', config.robot.position_gain),
            )
        
        # Perception settings
        if 'perception' in data:
            perc = data['perception']
            config.perception = PerceptionConfig(
                model=perc.get('model', config.perception.model),
                input_size=perc.get('input_size', config.perception.input_size),
                feature_dim=perc.get('feature_dim', config.perception.feature_dim),
                num_classes=perc.get('num_classes', config.perception.num_classes),
                checkpoint=perc.get('checkpoint', config.perception.checkpoint),
            )
        
        # Servoing settings
        if 'servoing' in data:
            servo = data['servoing']
            config.servoing = ServoingConfig(
                gain=servo.get('gain', config.servoing.gain),
                convergence_threshold=servo.get('convergence_threshold', config.servoing.convergence_threshold),
                max_iterations=servo.get('max_iterations', config.servoing.max_iterations),
                target_height=servo.get('target_height', config.servoing.target_height),
                velocity_limit=servo.get('velocity_limit', config.servoing.velocity_limit),
            )
        
        # Training settings
        if 'training' in data:
            train = data['training']
            config.training = TrainingConfig(
                batch_size=train.get('batch_size', config.training.batch_size),
                learning_rate=train.get('learning_rate', config.training.learning_rate),
                epochs=train.get('epochs', config.training.epochs),
                train_samples=train.get('train_samples', config.training.train_samples),
                val_samples=train.get('val_samples', config.training.val_samples),
            )
        
        # Objects
        if 'objects' in data:
            config.objects = [
                ObjectInfo(name=obj['name'], class_id=obj['class_id'])
                for obj in data['objects']
            ]
        
        # Paths
        if 'paths' in data:
            paths = data['paths']
            config.data_dir = Path(paths.get('data_dir', 'data'))
            config.models_dir = Path(paths.get('models_dir', 'models'))
            config.videos_dir = Path(paths.get('videos_dir', 'videos'))
        
        return config
    
    def get_object_name(self, class_id: int) -> str:
        """Get object name from class ID."""
        for obj in self.objects:
            if obj.class_id == class_id:
                return obj.name
        return "unknown"
    
    def get_class_id(self, name: str) -> int:
        """Get class ID from object name."""
        for obj in self.objects:
            if obj.name == name:
                return obj.class_id
        return -1


def load_config(config_path: str = None) -> Config:
    """Load configuration from default or specified path."""
    if config_path is None:
        # Try to find default config
        project_root = Path(__file__).parent.parent
        config_path = project_root / "configs" / "default.yaml"
    
    if os.path.exists(config_path):
        return Config.from_yaml(config_path)
    else:
        print(f"Warning: Config file not found at {config_path}, using defaults")
        return Config()

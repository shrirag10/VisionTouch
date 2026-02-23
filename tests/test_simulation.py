"""
Unit tests for simulation module.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPandaEnvironment:
    """Tests for PandaEnvironment class."""
    
    @pytest.fixture
    def env(self):
        """Create environment for testing."""
        from visiontouch.simulation.environment import PandaEnvironment
        env = PandaEnvironment(gui=False)
        yield env
        env.close()
    
    def test_initialization(self, env):
        """Test environment initializes correctly."""
        assert env.robot_id is not None
        assert env.plane_id is not None
        assert env.physics_client is not None
    
    def test_reset(self, env):
        """Test reset returns to home position."""
        positions = env.reset()
        assert len(positions) == 7
        assert isinstance(positions, np.ndarray)
    
    def test_get_joint_positions(self, env):
        """Test getting joint positions."""
        positions = env.get_joint_positions()
        assert len(positions) == 7
        assert all(isinstance(p, (int, float)) for p in positions)
    
    def test_get_ee_pose(self, env):
        """Test getting end-effector pose."""
        position, orientation = env.get_ee_pose()
        assert len(position) == 3
        assert len(orientation) == 4  # Quaternion
    
    def test_step(self, env):
        """Test simulation stepping."""
        env.step(n_steps=10)
        # No exception = success


class TestWristCamera:
    """Tests for WristCamera class."""
    
    @pytest.fixture
    def setup(self):
        """Create environment and camera for testing."""
        from visiontouch.simulation.environment import PandaEnvironment
        from visiontouch.simulation.camera import WristCamera
        
        env = PandaEnvironment(gui=False)
        camera = WristCamera(
            robot_id=env.robot_id,
            ee_link=env.EE_LINK,
            width=640,
            height=480,
        )
        yield env, camera
        env.close()
    
    def test_capture(self, setup):
        """Test image capture."""
        env, camera = setup
        rgb, depth, seg = camera.capture()
        
        assert rgb.shape == (480, 640, 3)
        assert depth.shape == (480, 640)
        assert seg.shape == (480, 640)
        assert rgb.dtype == np.uint8
    
    def test_intrinsics(self, setup):
        """Test camera intrinsics."""
        _, camera = setup
        intrinsics = camera.intrinsics
        
        assert intrinsics.width == 640
        assert intrinsics.height == 480
        assert intrinsics.fx > 0
        assert intrinsics.fy > 0
    
    def test_pixel_to_world(self, setup):
        """Test pixel to world transformation."""
        _, camera = setup
        point = camera.pixel_to_world(320, 240, 1.0)
        
        assert len(point) == 3
        assert all(isinstance(p, (int, float)) for p in point)


class TestYCBObjectLoader:
    """Tests for YCBObjectLoader class."""
    
    @pytest.fixture
    def setup(self):
        """Create environment and loader for testing."""
        from visiontouch.simulation.environment import PandaEnvironment
        from visiontouch.simulation.objects import YCBObjectLoader
        
        env = PandaEnvironment(gui=False)
        loader = YCBObjectLoader()
        yield env, loader
        loader.remove_all_objects()
        env.close()
    
    def test_object_names(self, setup):
        """Test available object names."""
        _, loader = setup
        names = loader.object_names
        
        assert len(names) == 5
        assert 'mustard_bottle' in names
        assert 'banana' in names
    
    def test_load_object(self, setup):
        """Test loading an object."""
        env, loader = setup
        obj_id = loader.load_object('mustard_bottle')
        
        assert obj_id is not None
        assert obj_id in loader.loaded_objects
    
    def test_get_object_pose(self, setup):
        """Test getting object pose."""
        env, loader = setup
        obj_id = loader.load_object('banana')
        
        pos, orn = loader.get_object_pose(obj_id)
        assert len(pos) == 3
        assert len(orn) == 4


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

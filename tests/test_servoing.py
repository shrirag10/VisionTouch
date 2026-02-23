"""
Unit tests for control module.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestVisualServoing:
    """Tests for VisualServoing class."""
    
    @pytest.fixture
    def servoing(self):
        """Create servoing controller for testing."""
        from visiontouch.control.servoing import VisualServoing
        return VisualServoing(
            gain=0.5,
            convergence_threshold=10.0,
            max_iterations=100,
            image_width=640,
            image_height=480,
        )
    
    def test_initialization(self, servoing):
        """Test servoing initializes correctly."""
        assert servoing.target_u == 320
        assert servoing.target_v == 240
        assert servoing.iteration == 0
    
    def test_compute_error(self, servoing):
        """Test error computation."""
        error_x, error_y, error_norm = servoing.compute_error(300, 260)
        
        assert error_x == 20  # 320 - 300
        assert error_y == -20  # 240 - 260
        assert error_norm == pytest.approx(np.sqrt(20**2 + 20**2))
    
    def test_is_converged(self, servoing):
        """Test convergence check."""
        assert servoing.is_converged(5.0) is True
        assert servoing.is_converged(15.0) is False
    
    def test_compute_simple_velocity(self, servoing):
        """Test velocity computation."""
        velocity, state = servoing.compute_simple_velocity(300, 260)
        
        assert len(velocity) == 3
        assert state.error_norm > 0
        assert state.iterations == 1
    
    def test_reset(self, servoing):
        """Test reset functionality."""
        servoing.compute_simple_velocity(300, 260)
        assert servoing.iteration == 1
        
        servoing.reset()
        assert servoing.iteration == 0


class TestKinematics:
    """Tests for Kinematics class."""
    
    @pytest.fixture
    def setup(self):
        """Create environment and kinematics for testing."""
        from visiontouch.simulation.environment import PandaEnvironment
        from visiontouch.control.kinematics import Kinematics
        
        env = PandaEnvironment(gui=False)
        kin = Kinematics(
            robot_id=env.robot_id,
            ee_link=env.EE_LINK,
            arm_joints=env.ARM_JOINTS,
        )
        yield env, kin
        env.close()
    
    def test_get_ee_pose(self, setup):
        """Test getting end-effector pose."""
        _, kin = setup
        position, orientation = kin.get_ee_pose()
        
        assert len(position) == 3
        assert len(orientation) == 4
    
    def test_solve_ik(self, setup):
        """Test inverse kinematics."""
        _, kin = setup
        target_pos = np.array([0.5, 0.0, 0.3])
        
        joint_positions = kin.solve_ik(target_pos)
        
        assert len(joint_positions) == 7
        assert all(isinstance(p, (int, float, np.floating)) for p in joint_positions)
    
    def test_quaternion_conversions(self, setup):
        """Test quaternion/euler conversions."""
        _, kin = setup
        
        euler = np.array([0.1, 0.2, 0.3])
        quat = kin.euler_to_quaternion(euler)
        euler_back = kin.quaternion_to_euler(quat)
        
        np.testing.assert_array_almost_equal(euler, euler_back, decimal=5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

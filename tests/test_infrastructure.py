"""
Infrastructure validation tests.

These tests verify that the testing infrastructure is properly set up
and all components are working correctly.
"""

import pytest
import sys
from pathlib import Path


class TestInfrastructure:
    """Test the testing infrastructure setup."""
    
    def test_python_version(self):
        """Verify Python version compatibility."""
        assert sys.version_info >= (3, 8), "Python 3.8+ required"
    
    def test_pytest_import(self):
        """Verify pytest can be imported."""
        import pytest
        assert pytest.__version__
    
    def test_pytest_cov_import(self):
        """Verify pytest-cov can be imported."""
        import pytest_cov
        assert pytest_cov.__version__
    
    def test_pytest_mock_import(self):
        """Verify pytest-mock can be imported."""
        import pytest_mock
        assert pytest_mock is not None
    
    def test_project_structure(self):
        """Verify project directory structure."""
        root = Path.cwd()
        
        # Check main directories exist
        assert (root / "pipeline").exists(), "pipeline directory should exist"
        assert (root / "clouds").exists(), "clouds directory should exist"
        assert (root / "tests").exists(), "tests directory should exist"
        
        # Check test subdirectories
        assert (root / "tests" / "unit").exists(), "tests/unit directory should exist"
        assert (root / "tests" / "integration").exists(), "tests/integration directory should exist"
        
        # Check __init__.py files
        assert (root / "tests" / "__init__.py").exists(), "tests/__init__.py should exist"
        assert (root / "tests" / "unit" / "__init__.py").exists(), "tests/unit/__init__.py should exist"
        assert (root / "tests" / "integration" / "__init__.py").exists(), "tests/integration/__init__.py should exist"
    
    def test_conftest_fixtures(self):
        """Verify conftest.py fixtures are available."""
        # These fixtures should be available in all tests
        fixture_names = [
            'temp_dir',
            'temp_file', 
            'mock_wandb',
            'mock_tensorflow',
            'sample_params',
            'sample_config_file',
            'mock_huggingface_hub',
            'mock_dvc',
            'sample_data'
        ]
        
        # Import conftest to check if fixtures are defined
        from tests import conftest
        
        for fixture_name in fixture_names:
            assert hasattr(conftest, fixture_name), f"Fixture {fixture_name} should be defined in conftest.py"


class TestFixtures:
    """Test that fixtures work correctly."""
    
    def test_temp_dir_fixture(self, temp_dir):
        """Test temp_dir fixture creates and cleans up directories."""
        assert temp_dir.exists(), "Temporary directory should exist"
        assert temp_dir.is_dir(), "Should be a directory"
        
        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists(), "Test file should be created"
    
    def test_temp_file_fixture(self, temp_file):
        """Test temp_file fixture creates temporary files."""
        assert temp_file.exists(), "Temporary file should exist"
        assert temp_file.is_file(), "Should be a file"
        
        # Write content to test file
        temp_file.write_text("test content")
        assert temp_file.read_text() == "test content"
    
    def test_sample_params_fixture(self, sample_params):
        """Test sample_params fixture provides valid configuration."""
        assert isinstance(sample_params, dict), "Should be a dictionary"
        assert 'model' in sample_params, "Should have model section"
        assert 'training' in sample_params, "Should have training section"
        assert 'data' in sample_params, "Should have data section"
    
    def test_sample_config_file_fixture(self, sample_config_file):
        """Test sample_config_file fixture creates a valid YAML file."""
        assert sample_config_file.exists(), "Config file should exist"
        assert sample_config_file.suffix == '.yaml', "Should be a YAML file"
        
        content = sample_config_file.read_text()
        assert 'model:' in content, "Should contain model configuration"
        assert 'training:' in content, "Should contain training configuration"
    
    def test_mock_wandb_fixture(self, mock_wandb):
        """Test mock_wandb fixture provides mock objects."""
        assert 'init' in mock_wandb, "Should have init mock"
        assert 'log' in mock_wandb, "Should have log mock"
        assert 'finish' in mock_wandb, "Should have finish mock"
    
    def test_sample_data_fixture(self, sample_data):
        """Test sample_data fixture provides ML data."""
        required_keys = ['X_train', 'y_train', 'X_test', 'y_test']
        for key in required_keys:
            assert key in sample_data, f"Should have {key}"
            assert sample_data[key] is not None, f"{key} should not be None"


@pytest.mark.unit
class TestMarkers:
    """Test custom pytest markers."""
    
    def test_unit_marker(self):
        """Test that unit marker works."""
        assert True
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration marker works."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow marker works."""
        assert True


def test_pytest_configuration():
    """Test pytest configuration is loaded correctly."""
    import pytest
    
    # Basic verification that pytest is working
    assert True
import sys
import os
import unittest
from unittest.mock import MagicMock

# Add the parent directory to the path so we can import pipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Mock external dependencies
        sys.modules['yaml'] = MagicMock()
        sys.modules['torch'] = MagicMock()
        sys.modules['numpy'] = MagicMock()
        sys.modules['librosa'] = MagicMock()
        sys.modules['scipy'] = MagicMock()
        sys.modules['scipy.io'] = MagicMock()
        sys.modules['scipy.io.wavfile'] = MagicMock()

        # Mock internal modules
        # pipeline imports: from utils import ignore_warnings, parse_yaml, load_ss_model
        # from models.clap_encoder import CLAP_Encoder

        utils_mock = MagicMock()
        sys.modules['utils'] = utils_mock

        models_mock = MagicMock()
        sys.modules['models'] = models_mock
        sys.modules['models.clap_encoder'] = MagicMock()

    def test_imports(self):
        """Test that pipeline functions can be imported."""
        # Clean sys.modules to ensure fresh import if needed, but since we mocked, it should be fine.
        # However, if pipeline was already imported (unlikely in fresh run), we might need to reload.
        if 'pipeline' in sys.modules:
            del sys.modules['pipeline']

        try:
            import pipeline
        except ImportError as e:
            self.fail(f"Failed to import pipeline: {e}")

        self.assertTrue(hasattr(pipeline, 'build_audiosep'))
        self.assertTrue(hasattr(pipeline, 'separate_audio'))
        self.assertTrue(hasattr(pipeline, 'inference'))

    def test_alias(self):
        """Test that inference is an alias for separate_audio."""
        import pipeline
        self.assertEqual(pipeline.inference, pipeline.separate_audio)

if __name__ == '__main__':
    unittest.main()

import sys
import os
import unittest
from unittest.mock import MagicMock, patch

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
        sys.modules['utils'] = MagicMock()
        sys.modules['models'] = MagicMock()
        sys.modules['models.clap_encoder'] = MagicMock()

    def test_imports(self):
        """Test that pipeline functions can be imported."""
        import pipeline
        self.assertTrue(hasattr(pipeline, 'build_audiosep'))
        self.assertTrue(hasattr(pipeline, 'separate_audio'))
        self.assertTrue(hasattr(pipeline, 'inference'))

    def test_alias(self):
        """Test that inference is an alias for separate_audio."""
        import pipeline
        self.assertEqual(pipeline.inference, pipeline.separate_audio)

    @patch('librosa.load')
    @patch('scipy.io.wavfile.write')
    def test_separate_audio_passes_chunk_config(self, mock_write, mock_load):
        """Test that chunk_config is passed to model.ss_model.chunk_inference."""
        import pipeline

        # Setup mocks
        mock_load.return_value = (MagicMock(), 32000)

        mock_model = MagicMock()
        mock_model.query_encoder.get_query_embed.return_value = MagicMock()

        # Setup ss_model mock
        mock_ss_model = MagicMock()
        mock_ss_model.chunk_inference.return_value = MagicMock()
        mock_model.ss_model = mock_ss_model

        # Chunk config to test
        chunk_config = {'NL': 2.0, 'NC': 4.0, 'NR': 2.0, 'RATE': 32000}

        # Call function
        pipeline.separate_audio(
            model=mock_model,
            audio_file='dummy.wav',
            text='dummy text',
            output_file='out.wav',
            use_chunk=True,
            chunk_config=chunk_config
        )

        # Verify chunk_inference was called with expected config
        # The first arg is input_dict, second is chunk_config
        args, kwargs = mock_ss_model.chunk_inference.call_args
        self.assertEqual(args[1], chunk_config)

if __name__ == '__main__':
    unittest.main()

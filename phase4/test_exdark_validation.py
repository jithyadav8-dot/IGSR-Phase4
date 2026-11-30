import json
from pathlib import Path
import tempfile
import unittest

from validate_exdark import validation_inventory, load_selected_config


class TestExdarkValidation(unittest.TestCase):
    def test_test_split_is_excluded_before_image_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'imageclasslist.txt'
            metadata.write_text('Name | Class | Light | In/Out | Train/Val/Test\n'
                                'train.jpg 1 1 1 1\nval.jpg 1 1 1 2\ntest.jpg 1 1 1 3\n')
            for name in ('train.jpg', 'val.jpg', 'test.jpg'):
                (root / name).write_bytes(b'not decoded during inventory')
            selected, report = validation_inventory(metadata, root)
            self.assertEqual([r['file'] for r in selected], ['val.jpg'])
            self.assertEqual(report['available_test_images_excluded'], 1)

    def test_duplicate_names_are_not_silently_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'metadata.txt'
            metadata.write_text('header\na.jpg 1 1 1 2\n')
            (root / 'a.jpg').touch()
            (root / 'nested').mkdir()
            (root / 'nested' / 'a.jpg').touch()
            with self.assertRaises(ValueError):
                validation_inventory(metadata, root)

    def test_selected_sigma_is_loaded_instead_of_api_default(self):
        params = load_selected_config(Path(__file__).with_name('provisional_phase4_config.json'))
        self.assertEqual(params['sigma'], .7)
        self.assertEqual(params['downsample_factor'], 2)
        self.assertEqual(params['method'], 'vector')


if __name__ == '__main__':
    unittest.main()

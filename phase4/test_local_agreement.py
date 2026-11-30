import unittest
import numpy as np
from structural_reliability import compute_structural_reliability, estimate_structural_reliability
from phase4_pipeline import estimate_phase4
from run_phase4_validation import parse_boxes


class TestLocalAgreement(unittest.TestCase):
    def fields(self, coarse_scale=1., opposite=False):
        x = np.full((15,17), .1, dtype=np.float32)
        zero = np.zeros_like(x)
        cx = x * np.float32(-coarse_scale if opposite else coarse_scale)
        return dict(gx=x,gy=zero,magnitude=x), dict(calibrated_gx=cx,calibrated_gy=zero,calibrated_magnitude=np.abs(cx))

    def test_tolerates_coarse_attenuation(self):
        fine,coarse=self.fields(.1)
        local=compute_structural_reliability(fine,coarse,'local_cosine')
        vector=compute_structural_reliability(fine,coarse,'vector')
        self.assertTrue(np.all(local>.99))
        self.assertTrue(np.all(vector<.21))

    def test_opposite_vectors_provide_no_support(self):
        fine,coarse=self.fields(opposite=True)
        self.assertTrue(np.all(compute_structural_reliability(fine,coarse,'local_cosine')==0))

    def test_flat_has_no_evidence(self):
        result=estimate_structural_reliability(np.full((31,35),.1,np.float32),method='local_cosine')
        np.testing.assert_array_equal(result['reliability'],0)

    def test_saturated_odd_size_survives_smoothing_roundoff(self):
        lum=np.ones((427,639),np.float32)
        lum[50:100,60:140]=.5
        result=estimate_phase4(lum)
        self.assertTrue(np.isfinite(result['reliability']).all())
        self.assertLessEqual(float(result['coarse']['downsampled'].max()),1)

    def test_no_nan_odd_shapes_and_no_mutation(self):
        lum=np.random.default_rng(23).random((39,43),dtype=np.float32);before=lum.copy()
        result=estimate_phase4(lum)
        r=result['reliability']
        self.assertEqual(r.shape,lum.shape);self.assertEqual(r.dtype,np.float32)
        self.assertTrue(np.isfinite(r).all());self.assertTrue(((r>=0)&(r<=1)).all())
        np.testing.assert_array_equal(lum,before)
        self.assertEqual(result['configuration']['sigma'],.7)
        self.assertEqual(result['method'],'local_cosine')

    def test_annotation_conversion_and_invalid_boxes(self):
        self.assertEqual(parse_boxes('% bbGt version=3\nCat 1 1 20 10 0',100,100,.5),[('Cat',0,0,10,5)])
        with self.assertRaises(ValueError):parse_boxes('Cat 1 1 -2 3',100,100,1)
        with self.assertRaises(ValueError):parse_boxes('Cat nan 1 2 3',100,100,1)


if __name__=='__main__':unittest.main()

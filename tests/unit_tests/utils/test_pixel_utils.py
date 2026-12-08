import unittest

import numpy as np

import peyes._utils.constants as cnst
from peyes._utils.pixel_utils import *


class TestPixelUtils(unittest.TestCase):
    D = 1  # distance from screen to eye
    PS = 1  # pixel size

    def test_cast_to_integers(self):
        xs = np.arange(0.1, 5.1, 1)
        ys = np.arange(5.1, 0.1, -1)
        self.assertTrue(
            np.allclose(np.vstack((xs, ys)).astype(int), np.vstack(cast_to_integers(xs, ys)))
        )
        xs[2] = np.nan
        ys[3] = np.nan
        expected = np.array([[0., 1., np.nan, 3., 4.], [5., 4., 3., np.nan, 1.]])
        self.assertTrue(
            np.allclose(expected, np.vstack(cast_to_integers(xs, ys)), equal_nan=True)
        )

    def test_line_dispersion(self):
        xs = np.arange(0, 5).astype(float)
        ys = np.arange(5, 0, -1).astype(float)
        self.assertEqual(8, line_dispersion(xs, ys))
        xs[2] = np.nan
        self.assertEqual(8, line_dispersion(xs, ys))

    def test_ellipse_dispersion(self):
        xs = np.arange(0, 5).astype(float)
        ys = np.arange(5, 0, -1).astype(float)
        self.assertTrue(np.isclose(np.pi * 4, ellipse_dispersion(xs, ys)))
        xs[2] = np.nan
        self.assertTrue(np.isclose(np.pi * 4, ellipse_dispersion(xs, ys)))

    def test_calculate_pixel_size(self):
        self.assertEqual(1, calculate_pixel_size(width=1, height=1, resolution=(1, 1)))
        self.assertEqual(0.5, calculate_pixel_size(width=1, height=1, resolution=(2, 2)))
        # 53.1 x 30.0 cm -> 60.9886 cm diagonal; 1920 x 1080 px -> 2202.907 px diagonal; 60.9886 / 2202.907
        self.assertTrue(np.isclose(
            0.0276855,
            calculate_pixel_size(width=cnst.TOBII_WIDTH, height=cnst.TOBII_HEIGHT, resolution=cnst.TOBII_RESOLUTION)
        ))

    def test_calculate_velocities(self):
        sqrt2 = np.sqrt(2)
        x_coords = np.arange(0, 5)
        y_coords1 = np.arange(0, 5)
        t_coords1 = np.arange(5)
        self.assertTrue(np.allclose(
            np.array([np.nan, sqrt2, sqrt2, sqrt2, sqrt2]) * cnst.MILLISECONDS_PER_SECOND,
            calculate_velocities(x_coords, y_coords1, t_coords1),
            equal_nan=True
        ))
        y_coords2 = np.zeros_like(x_coords)
        self.assertTrue(np.allclose(
            np.array([np.nan, 1, 1, 1, 1]) * cnst.MILLISECONDS_PER_SECOND,
            calculate_velocities(x_coords, y_coords2, t_coords1),
            equal_nan=True
        ))
        t_coords2 = t_coords1 * 2
        self.assertTrue(np.allclose(
            np.array([np.nan, 0.5, 0.5, 0.5, 0.5]) * cnst.MILLISECONDS_PER_SECOND,
            calculate_velocities(x_coords, y_coords2, t_coords2),
            equal_nan=True
        ))
        y_coords3 = y_coords1.copy().astype(float)
        y_coords3[2] = np.nan

        self.assertTrue(np.allclose(
            np.array([np.nan, sqrt2, np.nan, np.nan, sqrt2]) * cnst.MILLISECONDS_PER_SECOND,
            calculate_velocities(x_coords, y_coords3, t_coords1),
            equal_nan=True
        ))
        t_coords3 = t_coords1[:-1].copy()
        self.assertRaises(ValueError, calculate_velocities, x_coords, y_coords1, t_coords3)

    def test_pixels_to_visual_angle(self):
        self.assertEqual(0, pixels_to_visual_angle(num_px=0, d=1, pixel_size=1))
        self.assertEqual(90, pixels_to_visual_angle(num_px=2, d=1, pixel_size=1))
        self.assertEqual(np.pi / 2, pixels_to_visual_angle(num_px=2, d=1, pixel_size=1, use_radians=True))
        self.assertTrue(np.isclose(60, pixels_to_visual_angle(num_px=2*np.sqrt(1/3), d=1, pixel_size=1)))
        self.assertTrue(np.isclose(
            np.pi * 2/3, pixels_to_visual_angle(num_px=2*np.sqrt(3), d=1, pixel_size=1, use_radians=True))
        )
        self.assertTrue(np.isnan(pixels_to_visual_angle(num_px=np.inf, d=1, pixel_size=1)))
        self.assertRaises(ValueError, pixels_to_visual_angle, num_px=-1, d=1, pixel_size=1)
        self.assertRaises(ValueError, pixels_to_visual_angle, num_px=1, d=-1, pixel_size=1)
        self.assertRaises(ValueError, pixels_to_visual_angle, num_px=1, d=1, pixel_size=-1)

    def test_visual_angle_to_pixels(self):
        self.assertEqual(0, visual_angle_to_pixels(angle=0, d=1, pixel_size=1))
        self.assertTrue(np.isclose(2, visual_angle_to_pixels(angle=90, d=1, pixel_size=1)))
        self.assertTrue(np.isclose(2, visual_angle_to_pixels(angle=np.pi / 2, d=1, pixel_size=1, use_radians=True)))
        self.assertTrue(np.isclose(2*np.sqrt(1/3), visual_angle_to_pixels(angle=60, d=1, pixel_size=1)))
        self.assertTrue(np.isclose(
            -2*np.sqrt(3), visual_angle_to_pixels(
                angle=-np.pi * 2/3, d=1, pixel_size=1, use_radians=True, keep_sign=True
            ))
        )
        self.assertTrue(np.isnan(visual_angle_to_pixels(angle=np.inf, d=1, pixel_size=1)))
        self.assertRaises(ValueError, visual_angle_to_pixels, angle=1, d=-1, pixel_size=1)
        self.assertRaises(ValueError, visual_angle_to_pixels, angle=1, d=1, pixel_size=-1)

    def test_calculate_azimuth(self):
        # angles are counter-clockwise from the positive x-axis, with y-axis pointing down
        self.assertEqual(0, calculate_azimuth(p1=(0, 0), p2=(0, 0), use_radians=False))
        self.assertEqual(45, calculate_azimuth(p1=(0, 0), p2=(1, -1), use_radians=False))
        self.assertEqual(315, calculate_azimuth(p1=(0, 0), p2=(1, 1), use_radians=False))
        self.assertEqual(90, calculate_azimuth(p1=(1, 1), p2=(1, -1), use_radians=False))
        self.assertEqual(180, calculate_azimuth(p1=(1, 1), p2=(1, -1), use_radians=False, zero_direction='S'))
        self.assertEqual(np.pi * 3 / 4, calculate_azimuth(p1=(1, 1), p2=(-2, -2), use_radians=True))
        self.assertEqual(np.pi, calculate_azimuth(p1=(1, 0), p2=(-1, 0), use_radians=True))
        self.assertEqual(np.pi * 5 / 4, calculate_azimuth(p1=(1, 0), p2=(0, 1), use_radians=True))
        self.assertEqual(np.pi * 3 / 4, calculate_azimuth(p1=(1, 0), p2=(0, 1), use_radians=True, zero_direction='N'))


class TestCalculateAccelerations(unittest.TestCase):

    def test_constant_acceleration_along_x(self):
        """ Positions 0, 1, 3, 6 px at 1 s steps have speeds 1, 2, 3 px/s and so a constant 1 px/s^2. """
        acc = calculate_accelerations(np.array([0., 1., 3., 6.]), np.zeros(4), np.array([0., 1000., 2000., 3000.]))
        np.testing.assert_array_equal([np.nan, np.nan, 1.0, 1.0], acc)

    def test_magnitude_combines_both_axes(self):
        """ Velocity (3, 4) -> (3, 4) -> (6, 8) px/s gives accelerations 0 and sqrt(3^2 + 4^2) = 5 px/s^2. """
        acc = calculate_accelerations(
            np.array([0., 3., 6., 12.]), np.array([0., 4., 8., 16.]), np.array([0., 1000., 2000., 3000.])
        )
        np.testing.assert_array_equal([np.nan, np.nan, 0.0, 5.0], acc)

    def test_time_is_converted_from_milliseconds(self):
        """ 0.5 s steps: speeds 2 and 6 px/s change by 4 px/s over 0.5 s, i.e. 8 px/s^2. """
        acc = calculate_accelerations(np.array([0., 1., 4.]), np.zeros(3), np.array([0., 500., 1000.]))
        np.testing.assert_array_equal([np.nan, np.nan, 8.0], acc)

    def test_length_mismatch_is_rejected(self):
        """ xs, ys and ts must be the same length. """
        with self.assertRaises(ValueError):
            calculate_accelerations(np.zeros(3), np.zeros(3), np.zeros(2))

    def test_short_inputs_preserve_input_length(self):
        """ Empty, 1-sample, and 2-sample inputs return all-NaN arrays matching len(ts). """
        for n in (0, 1):
            vel = calculate_velocities(np.zeros(n), np.zeros(n), np.arange(n, dtype=float))
            self.assertEqual((n,), vel.shape)
            self.assertTrue(np.all(np.isnan(vel)))
        for n in (0, 1, 2):
            acc = calculate_accelerations(np.zeros(n), np.zeros(n), np.arange(n, dtype=float))
            self.assertEqual((n,), acc.shape)
            self.assertTrue(np.all(np.isnan(acc)))

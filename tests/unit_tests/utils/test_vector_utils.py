import unittest

import numpy as np

from peyes._utils.vector_utils import *


class TestVectorUtils(unittest.TestCase):

    def test_is_one_dimensional(self):
        self.assertTrue(is_one_dimensional([1, 2, 3]))
        self.assertTrue(is_one_dimensional([[1], [2], [3]]))
        self.assertTrue(is_one_dimensional([[1, 2, 3]]))
        self.assertFalse(is_one_dimensional([[1, 2], [3, 4]]))
        self.assertRaises(ValueError, is_one_dimensional, [[1, 2], [3]])

    def test_pair_boolean_arrays(self):
        arr1 = np.array([True, False, True, False, True])
        arr2 = np.array([False, True, True, False, True])
        obs = pair_boolean_arrays(arr1, arr2)
        exp = np.array([[0, 1], [2, 2], [4, 4]])
        self.assertTrue(np.array_equal(obs, exp))
        arr2 = np.array([False, True, False, False, True])
        obs = pair_boolean_arrays(arr1, arr2)
        exp = np.array([[0, 1], [4, 4]])
        self.assertTrue(np.array_equal(obs, exp))
        arr2 = np.array([True, True, False, False, True])
        obs = pair_boolean_arrays(arr1, arr2)
        exp = np.array([[0, 0], [4, 4]])
        self.assertTrue(np.array_equal(obs, exp))
        arr2 = np.array([False, False, False, False, False])
        obs = pair_boolean_arrays(arr1, arr2)
        exp = np.empty((0, 2))
        self.assertTrue(np.array_equal(obs, exp))
        arr2 = np.array([True, False, True])
        obs = pair_boolean_arrays(arr1, arr2)
        exp = np.array([[0, 0], [2, 2]])
        self.assertTrue(np.array_equal(obs, exp))
        pulse1 = np.zeros(11, dtype=bool)
        pulse2 = np.zeros(11, dtype=bool)
        pulse1[[0, 4, 8]] = True
        pulse2[[2, 6, 10]] = True
        self.assertTrue(np.array_equal(pair_boolean_arrays(pulse1, pulse2), np.array([[0, 2], [4, 6], [8, 10]])))
        self.assertRaises(ValueError, pair_boolean_arrays, [[True, False], [True, False]], [True, False])
        self.assertRaises(ValueError, pair_boolean_arrays, [True, False], [[True, False], [True, False]])

    def test_get_chunk_indices(self):
        self.assertEqual([], get_chunk_indices([]))
        arr = [1, 1, 1, 2, 2, 3, 3, 3, 3]
        obs = get_chunk_indices(arr)
        exp = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5, 6, 7, 8])]
        self.assertTrue(all([np.array_equal(o, e, equal_nan=True) for o, e in zip(obs, exp)]))
        arr[2] = np.nan
        obs = get_chunk_indices(arr)
        exp = [np.array([0, 1]), np.array([2]), np.array([3, 4]), np.array([5, 6, 7, 8])]
        self.assertTrue(all([np.array_equal(o, e, equal_nan=True) for o, e in zip(obs, exp)]))
        arr = np.arange(-5, 5)
        obs = get_chunk_indices(arr)
        exp = [np.array([i]) for i in range(10)]
        self.assertTrue(all([np.array_equal(o, e, equal_nan=True) for o, e in zip(obs, exp)]))

    def test_merge_chunks(self):
        self.assertEqual(0, len(merge_chunks(np.array([]), 2)))
        arr = np.array([1, 1, 1, 1, 2, 2, 1, 1, 1])
        self.assertTrue(np.array_equal(merge_chunks(arr, 2), np.ones_like(arr)))
        self.assertTrue(np.array_equal(merge_chunks(arr, 2, exclude_values={1}), arr))
        self.assertTrue(np.array_equal(merge_chunks(arr, 1), arr))
        arr = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3])
        self.assertTrue(np.array_equal(merge_chunks(arr, 2), arr))
        self.assertTrue(np.array_equal(merge_chunks(arr, 1), arr))
        self.assertRaises(ValueError, merge_chunks, np.array([[1, 2], [3, 4]]), 2)
        self.assertRaises(ValueError, merge_chunks, np.array([1, 2, 3]), -1)

    def test_reset_short_chunks(self):
        self.assertEqual(0, len(reset_short_chunks(np.array([]), 2, 0)))
        arr = np.array([1, 1, 1, 1, 2, 2, 1, 1, 1])
        self.assertTrue(np.array_equal(reset_short_chunks(arr, 3, 0), np.array([1, 1, 1, 1, 0, 0, 1, 1, 1])))
        self.assertTrue(np.array_equal(reset_short_chunks(arr, 2, 0), arr))
        arr = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3])
        self.assertTrue(np.array_equal(reset_short_chunks(arr, 3, 0), np.array([1, 1, 1, 1, 0, 0, 3, 3, 3])))
        self.assertTrue(np.array_equal(reset_short_chunks(arr, 2, 0), arr))
        self.assertRaises(ValueError, reset_short_chunks, np.array([[1, 2], [3, 4]]), 2, 0)
        self.assertRaises(ValueError, reset_short_chunks, np.array([1, 2, 3]), -1, 0)

    def test_two_dimensional_row_and_column_vectors(self):
        """
        C-20: is_one_dimensional accepts (1, n) and (n, 1), but these three functions assumed a true 1-D
        array and produced silently wrong results for the other two shapes.
        """
        flat = np.array([1, 1, 2, 2, 2, 3])
        for arr in (flat, flat.reshape(1, -1), flat.reshape(-1, 1)):
            with self.subTest(shape=arr.shape):
                self.assertEqual(3, len(get_chunk_indices(arr)))
                self.assertEqual((len(flat),), merge_chunks(arr, 1).shape)
                self.assertEqual((len(flat),), reset_short_chunks(arr, 2, 0).shape)

    def test_two_dimensional_results_match_flat(self):
        flat = np.array([1, 1, 1, 2, 1, 1, 1])
        self.assertTrue(np.array_equal(merge_chunks(flat, 1), merge_chunks(flat.reshape(1, -1), 1)))
        self.assertTrue(np.array_equal(reset_short_chunks(flat, 2, 0), reset_short_chunks(flat.reshape(-1, 1), 2, 0)))

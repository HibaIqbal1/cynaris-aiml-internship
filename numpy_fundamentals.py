import numpy as np
import pandas as pd

# 1. Create 1D, 2D, and 3D arrays and verify shapes
arr_1d = np.array([10, 20, 30, 40, 50])
arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
arr_3d = np.arange(12).reshape(2, 2, 3)

print("1D Array:", arr_1d, "| Shape:", arr_1d.shape)
print("2D Array:\n", arr_2d, "\nShape:", arr_2d.shape)
print("3D Array:\n", arr_3d, "\nShape:", arr_3d.shape)

# 2. Broadcasting, vectorized operations, and matrix multiplication (no Python loops)
scaled_1d = arr_1d * 1.5  # Vectorized scaling
broadcast_sum = arr_2d + np.array([10, 20, 30])  # Row-wise broadcasting

mat_a = np.array([[2, 4], [6, 8]])
mat_b = np.array([[1, 3], [5, 7]])
mat_mul = np.matmul(mat_a, mat_b)  # Matrix multiplication (mat_a @ mat_b)

print("\nVectorized 1D (*1.5):", scaled_1d)
print("Broadcasted 2D (+ [10, 20, 30]):\n", broadcast_sum)
print("Matrix Multiplication:\n", mat_mul)

# 3. Calculate mean, std, and correlation on a CSV dataset
# Generates sample_scores.csv automatically so the script runs cleanly anywhere
csv_data = """study_hours,attendance_pct,exam_score
2.5,72,58
3.0,78,64
4.5,85,76
5.0,88,81
6.5,92,89
7.0,95,94
"""
with open("sample_scores.csv", "w") as f:
    f.write(csv_data)

df = pd.read_csv("sample_scores.csv")
hours = df["study_hours"].to_numpy()
scores = df["exam_score"].to_numpy()

mean_score = np.mean(scores)
std_score = np.std(scores)
corr_matrix = np.corrcoef(hours, scores)

print(f"\nExam Score Mean: {mean_score:.2f}")
print(f"Exam Score Std Dev: {std_score:.2f}")
print("Correlation Matrix (Study Hours vs Exam Score):\n", corr_matrix)
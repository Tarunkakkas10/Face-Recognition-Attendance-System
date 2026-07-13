import pandas as pd
import os  

csv_file = "attendance.csv"
excel_file = "attendance.xlsx"

if not os.path.exists(csv_file):
    print("attendance.csv not found. Run main.py first.")
    exit()

df = pd.read_csv(csv_file)
df.to_excel(excel_file, index=False)

print("Attendance exported to attendance.xlsx")

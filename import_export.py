import pandas as pd

# Import data from a CSV file
data = pd.read_csv("sample_data.csv")
print("Data imported from CSV:")
print(data.head())  # Add parentheses to call the method

# Import data from an Excel file
excel_data = pd.read_excel("sample_data.xlsx")
print("\nData imported from Excel:")
print(excel_data.head())

# Export data to CSV
data.to_csv("exported_data.csv", index=False)
print("\nData exported to 'exported_data.csv' successfully.")

# Export data to Excel
data.to_excel("exported_data.xlsx", index=False)
print("Data exported to 'exported_data.xlsx' successfully.")

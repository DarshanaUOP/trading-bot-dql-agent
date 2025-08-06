import csv
import os

LOGS_LOCATION = 'logs/'

class CSVLogger:
    def __init__(self, filename, headers):
        # Ensure the directory exists
        os.makedirs(LOGS_LOCATION, exist_ok=True)
        
        self.filename = LOGS_LOCATION + filename
        self.headers = headers

        # Check if file exists; if not, create it and write headers
        if not os.path.isfile(self.filename):
            with open(self.filename, mode='w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=self.headers)
                writer.writeheader()  # Write headers only once

    def append_row(self, data_dict):
        """Append a row (as a dictionary) to the CSV file."""
        with open(self.filename, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=self.headers)
            writer.writerow(data_dict)

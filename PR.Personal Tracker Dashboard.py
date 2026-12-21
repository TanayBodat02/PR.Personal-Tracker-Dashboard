from pathlib import Path
from datetime import datetime, date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class FitnessTracker:
    """Store, validate, analyse, filter and visualize fitness activities."""

    COLUMNS = ["Date", "Activity Type", "Duration (Minutes)", "Calories Burned"]

    def __init__(self, filename="fitness_activities.csv"):
        self.filename = Path(filename)
        self.data = self._load_data()

    def _create_sample_data(self):
        """Create a sample CSV file when no dataset exists."""
        sample = pd.DataFrame([
            ["2026-12-01", "Running", 30, 300],
            ["2026-12-02", "Yoga", 45, 150],
            ["2026-12-03", "Cycling", 40, 280],
            ["2026-12-04", "Running", 35, 350],
            ["2026-12-05", "Walking", 50, 180],
            ["2026-12-06", "Cycling", 60, 420],
            ["2026-12-07", "Yoga", 30, 100],
            ["2026-12-08", "Running", 25, 250],
            ["2026-12-09", "Walking", 40, 145],
            ["2026-12-10", "Cycling", 45, 315],
            ["2026-12-11", "Yoga", 50, 170],
            ["2026-12-12", "Running", 40, 390],
        ], columns=self.COLUMNS)
        sample.to_csv(self.filename, index=False)
        print(f"Sample dataset created: {self.filename}")

    def _load_data(self):
        """Load and clean the CSV file; create a sample file if needed."""
        if not self.filename.exists():
            self._create_sample_data()

        try:
            df = pd.read_csv(self.filename)
            missing = [col for col in self.COLUMNS if col not in df.columns]
            if missing:
                raise ValueError("CSV is missing required columns: " + ", ".join(missing))

            df = df[self.COLUMNS].copy()
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df["Activity Type"] = df["Activity Type"].astype("string").str.strip()
            df["Duration (Minutes)"] = pd.to_numeric(
                df["Duration (Minutes)"], errors="coerce"
            )
            df["Calories Burned"] = pd.to_numeric(
                df["Calories Burned"], errors="coerce"
            )

            # Remove incomplete or invalid records.
            df = df.dropna(subset=self.COLUMNS)
            df = df[
                (df["Activity Type"] != "")
                & (df["Duration (Minutes)"] > 0)
                & (df["Calories Burned"] > 0)
            ]
            df["Duration (Minutes)"] = df["Duration (Minutes)"].astype(float)
            df["Calories Burned"] = df["Calories Burned"].astype(float)
            return df.sort_values("Date").reset_index(drop=True)

        except (pd.errors.EmptyDataError, FileNotFoundError):
            print("Dataset is empty or unavailable. Starting with an empty dataset.")
            return pd.DataFrame(columns=self.COLUMNS)
        except (ValueError, pd.errors.ParserError) as error:
            print(f"Could not load dataset: {error}")
            return pd.DataFrame(columns=self.COLUMNS)

    def save_data(self):
        """Save current activities to CSV."""
        output = self.data.copy()
        if not output.empty:
            output["Date"] = output["Date"].dt.strftime("%Y-%m-%d")
        output.to_csv(self.filename, index=False)

    def log_activity(self, activity_type, duration, calories, activity_date=None):
        """Validate and add one activity record."""
        activity_type = str(activity_type).strip().title()
        if not activity_type:
            raise ValueError("Activity type cannot be empty.")

        try:
            duration = float(duration)
            calories = float(calories)
        except (TypeError, ValueError):
            raise ValueError("Duration and calories must be numeric values.")

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be a positive number.")
        if not np.isfinite(calories) or calories <= 0:
            raise ValueError("Calories must be a positive number.")

        if activity_date is None or str(activity_date).strip() == "":
            activity_date = date.today()
        else:
            try:
                activity_date = pd.to_datetime(activity_date, format="%Y-%m-%d")
            except (ValueError, TypeError):
                raise ValueError("Date must use YYYY-MM-DD format.")

        new_record = pd.DataFrame([{
            "Date": pd.Timestamp(activity_date),
            "Activity Type": activity_type,
            "Duration (Minutes)": duration,
            "Calories Burned": calories
        }])
        self.data = pd.concat([self.data, new_record], ignore_index=True)
        self.data = self.data.sort_values("Date").reset_index(drop=True)
        self.save_data()
        print("Activity successfully logged.")

    def calculate_metrics(self):
        """Calculate total calories, average duration and activity frequency."""
        if self.data.empty:
            return {
                "total_calories": 0.0,
                "average_duration": 0.0,
                "activity_frequency": 0,
                "total_duration": 0.0,
                "calories_per_minute": 0.0
            }

        durations = self.data["Duration (Minutes)"].to_numpy(dtype=float)
        calories = self.data["Calories Burned"].to_numpy(dtype=float)

        total_duration = float(np.sum(durations))
        total_calories = float(np.sum(calories))
        return {
            "total_calories": total_calories,
            "average_duration": float(np.mean(durations)),
            "activity_frequency": int(len(self.data)),
            "total_duration": total_duration,
            "calories_per_minute": (
                total_calories / total_duration if total_duration else 0.0
            )
        }

    def filter_activities(self, condition=None, start_date=None, end_date=None):
        """Filter by activity type and/or inclusive date range."""
        filtered = self.data.copy()

        if condition:
            filtered = filtered[
                filtered["Activity Type"].str.casefold() == str(condition).strip().casefold()
            ]

        if start_date:
            start = pd.to_datetime(start_date, format="%Y-%m-%d", errors="raise")
            filtered = filtered[filtered["Date"] >= start]

        if end_date:
            end = pd.to_datetime(end_date, format="%Y-%m-%d", errors="raise")
            filtered = filtered[filtered["Date"] <= end]

        if start_date and end_date and pd.to_datetime(start_date) > pd.to_datetime(end_date):
            raise ValueError("Start date cannot be later than end date.")

        return filtered.reset_index(drop=True)

    def generate_report(self):
        """Print a readable summary and grouped activity statistics."""
        print("\n========== FITNESS REPORT ==========")
        if self.data.empty:
            print("No activity records available.")
            print("Log an activity to begin tracking your fitness.")
            print("====================================\n")
            return

        metrics = self.calculate_metrics()
        print(f"Total activities       : {metrics['activity_frequency']}")
        print(f"Total calories burned  : {metrics['total_calories']:.2f}")
        print(f"Average duration       : {metrics['average_duration']:.2f} minutes")
        print(f"Total duration         : {metrics['total_duration']:.2f} minutes")
        print(f"Calories per minute    : {metrics['calories_per_minute']:.2f}")

        print("\nActivity-wise summary:")
        summary = self.data.groupby("Activity Type").agg(
            Activities=("Activity Type", "count"),
            Total_Minutes=("Duration (Minutes)", "sum"),
            Total_Calories=("Calories Burned", "sum"),
            Average_Calories=("Calories Burned", "mean")
        ).round(2)
        print(summary.to_string())

        weekly = self.data.set_index("Date").resample("W")["Calories Burned"].sum()
        print("\nWeekly calories burned:")
        print(weekly.to_string())
        print("====================================\n")

    def visualize_data(self):
        """Display bar, line, pie and heatmap charts."""
        if self.data.empty:
            print("No data available. Add activities before creating charts.")
            return

        sns.set_theme(style="whitegrid")
        grouped = self.data.groupby("Activity Type").agg(
            duration=("Duration (Minutes)", "sum"),
            calories=("Calories Burned", "sum")
        )

        plt.figure(figsize=(9, 5))
        sns.barplot(x=grouped.index, y=grouped["duration"])
        plt.title("Total Time Spent on Each Activity")
        plt.xlabel("Activity Type")
        plt.ylabel("Duration (Minutes)")
        plt.xticks(rotation=25)
        plt.tight_layout()
        plt.show()

       
        daily = self.data.groupby("Date")["Calories Burned"].sum().sort_index()
        plt.figure(figsize=(9, 5))
        plt.plot(daily.index, daily.values, marker="o", linewidth=2)
        plt.title("Calories Burned Over Time")
        plt.xlabel("Date")
        plt.ylabel("Calories Burned")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

      
        counts = self.data["Activity Type"].value_counts()
        plt.figure(figsize=(7, 7))
        plt.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90
        )
        plt.title("Percentage Distribution of Activities")
        plt.tight_layout()
        plt.show()

  
        plt.figure(figsize=(6, 4))
        correlation = self.data[
            ["Duration (Minutes)", "Calories Burned"]
        ].corr()
        sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Duration and Calories Burned Correlation")
        plt.tight_layout()
        plt.show()


def get_positive_number(prompt):
    """Read a positive numeric value from the user."""
    while True:
        value = input(prompt).strip()
        try:
            number = float(value)
            if np.isfinite(number) and number > 0:
                return number
            print("Please enter a number greater than zero.")
        except ValueError:
            print("Invalid input. Please enter a numeric value.")


def main():
    tracker = FitnessTracker()

    while True:
        print("\n========== FITNESS TRACKER ==========")
        print("1. Log a new activity")
        print("2. View all activities")
        print("3. Calculate fitness metrics")
        print("4. Filter activities")
        print("5. Generate fitness report")
        print("6. Display visualizations")
        print("7. Exit")

        choice = input("Enter your choice (1-7): ").strip()

        if choice == "1":
            activity = input("Enter activity type (Running/Yoga/Cycling etc.): ")
            duration = get_positive_number("Enter duration in minutes: ")
            calories = get_positive_number("Enter calories burned: ")
            activity_date = input("Enter date (YYYY-MM-DD) or press Enter for today: ")
            try:
                tracker.log_activity(activity, duration, calories, activity_date)
            except ValueError as error:
                print("Error:", error)

        elif choice == "2":
            if tracker.data.empty:
                print("No activities found.")
            else:
                display = tracker.data.copy()
                display["Date"] = display["Date"].dt.strftime("%Y-%m-%d")
                print(display.to_string(index=False))

        elif choice == "3":
            metrics = tracker.calculate_metrics()
            print("\nFitness Metrics")
            print(f"Total calories burned : {metrics['total_calories']:.2f}")
            print(f"Average duration      : {metrics['average_duration']:.2f} minutes")
            print(f"Activity frequency    : {metrics['activity_frequency']}")
            print(f"Total duration        : {metrics['total_duration']:.2f} minutes")
            print(f"Calories per minute   : {metrics['calories_per_minute']:.2f}")

        elif choice == "4":
            activity = input("Activity type (Enter to skip): ").strip() or None
            start = input("Start date YYYY-MM-DD (Enter to skip): ").strip() or None
            end = input("End date YYYY-MM-DD (Enter to skip): ").strip() or None
            try:
                result = tracker.filter_activities(activity, start, end)
                if result.empty:
                    print("No matching activities found.")
                else:
                    print(result.to_string(index=False))
            except (ValueError, TypeError) as error:
                print("Invalid filter:", error)

        elif choice == "5":
            tracker.generate_report()

        elif choice == "6":
            tracker.visualize_data()

        elif choice == "7":
            print("Thank you for using Fitness Tracker. Goodbye!")
            break

        else:
            print("Invalid choice. Please select a number from 1 to 7.")


if __name__ == "__main__":
    main()
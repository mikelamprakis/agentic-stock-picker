from datetime import datetime
from src.crew import StockPicker

def run():
    inputs = {
        'sector' : 'Technology',
        'current_date': str(datetime.now())
    }

    result = StockPicker().crew().kickoff(inputs=inputs)
    print("\n\n=== FINAL DECISION ===\n\n")
    print(result.raw)


if __name__ == "__main__":
    run()
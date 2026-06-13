# fitness_buddy.py

import requests
from langchain.schema import HumanMessage, AIMessage
from langchain.chat_models import ChatOpenAI  # Replace with IBM watsonx.ai connector

# IBM watsonx.ai API details
IBM_API_KEY = "<1d1d2728dbff8ec4e345a22306c6b406>"
IBM_ENDPOINT = "https://api.ibm.com/watsonx.ai/v1/generate"

def call_ibm_granite(model_id, prompt):
    headers = {
        "Authorization": f"Bearer {IBM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model_id": model_id,
        "input": prompt,
        "parameters": {
            "temperature": 0.7,
            "max_new_tokens": 300
        }
    }
    response = requests.post(IBM_ENDPOINT, headers=headers, json=payload)
    return response.json()["results"][0]["generated_text"]

# Agents
def workout_agent(user_input):
    return call_ibm_granite("granite-4.0-8b-instruct", f"Suggest a workout for: {user_input}")

def motivation_agent(user_input):
    return call_ibm_granite("granite-4.0-8b-instruct", f"Give motivational advice for: {user_input}")

def nutrition_agent(user_input):
    return call_ibm_granite("granite-4.0-8b-instruct", f"Suggest a healthy meal plan for: {user_input}")

def habit_tracker_agent(user_input):
    return call_ibm_granite("granite-4.0-8b-instruct", f"Track progress and habits for: {user_input}")

# Orchestration
def fitness_buddy(user_query):
    workout = workout_agent(user_query)
    motivation = motivation_agent(user_query)
    nutrition = nutrition_agent(user_query)
    habit = habit_tracker_agent(user_query)

    return {
        "Workout Plan": workout,
        "Motivation": motivation,
        "Nutrition": nutrition,
        "Habit Tracking": habit
    }

# Example run
if __name__ == "__main__":
    user_query = "I want to lose weight and build stamina"
    result = fitness_buddy(user_query)
    for key, value in result.items():
        print(f"{key}: {value}\n")

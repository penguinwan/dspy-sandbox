import dspy
import os
from dotenv import load_dotenv


load_dotenv()

API_KEY=os.getenv('OPENAI_API_KEY')
lm = dspy.LM("openai/gpt-6-luna", api_key=API_KEY)
dspy.configure(lm=lm)

haiku_signature = "subject -> haiku"
haiku_generator = dspy.Predict(haiku_signature)
result = haiku_generator(subject="Weather")

print(result.haiku)
print(dspy.inspect_history(n=1))

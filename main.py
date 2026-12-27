import dspy
import os
from dotenv import load_dotenv


load_dotenv()

API_KEY=os.getenv('OPENAI_API_KEY')

#lm = dspy.LM(
#    "deepseek-flash",
#    api_base="https://api.deepseek.com",
#    api_key=API_KEY,
#)
lm = dspy.LM("openai/gpt-6-luna", api_key=API_KEY)

dspy.configure(lm=lm)

print(lm("What is the capital of France?"))
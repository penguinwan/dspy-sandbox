import dspy
import os
from dotenv import load_dotenv
import wikipedia


class AudioGuide(dspy.Module):
	def __init__(self):
		super().__init__()
		load_dotenv()

		self.api_key = os.getenv('OPENAI_API_KEY')
		lm = dspy.LM("openai/gpt-6-luna", api_key=self.api_key)
		dspy.configure(lm=lm)

		self.web_scrapper = dspy.ReAct(
			"tourist_spot: str, target_audience_age: int -> introduction, fun_facts: list[str]",
			tools=[self.wikipedia_search, self.get_wikipedia_page]
		)

		self.story_presenter = dspy.Predict(
			"introduction, fun_facts: list[str], num_of_words -> paragraph"
		)
	
	def wikipedia_search(query: str) -> list[str]:
		"""Search Wikipedia for the given query and return a list of page titles."""
		return wikipedia.search(query)

	def get_wikipedia_page(title: str) -> str:
		"""Get the content of a Wikipedia page given its title."""
		return wikipedia.page(title).content

	def forward(self, tourist_spot: str, target_audience_age: int, num_of_words: int) -> dspy.Prediction:
		candidate = self.web_scrapper(tourist_spot=tourist_spot, target_audience_age=target_audience_age)

		print(dspy.inspect_history(n=1))

		result = self.story_presenter(introduction=candidate.introduction, fun_facts=candidate.fun_facts, num_of_words=num_of_words)

		print(dspy.inspect_history(n=1))

		return result


audio_guide = AudioGuide()
result = audio_guide("Shanghai", 10, 500)
print(result.paragraph)

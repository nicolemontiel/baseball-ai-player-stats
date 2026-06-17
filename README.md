# Baseball AI Player Stats App

This is a simple Python Streamlit app that:

- Fetches baseball player stats from:
  https://api.hirefraction.com/api/test/baseball
- Shows a searchable player list
- Lets you click into a player detail page
- Displays full player stats
- Generates a short player description based on the player's stats

## How to run on Windows

1. Download or unzip this folder.

2. Open Command Prompt or PowerShell inside the folder.

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate it:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the app:

```bash
streamlit run app.py
```

## Optional: use real AI

The app works without a paid AI key by using a local generated summary.

To use OpenAI-generated summaries:

1. Set your API key:

```bash
setx OPENAI_API_KEY "your_api_key_here"
```

2. Close and reopen your terminal.

3. Run the app again:

```bash
streamlit run app.py
```

4. Turn on the sidebar toggle:
"Use real AI if OPENAI_API_KEY is available"

## Notes

The API field called "third baseman" appears to represent triples because it is grouped with batting stat fields. The app displays it as "Triples."

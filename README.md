<p align="center">
  <img src="docs/images/banner.webp" alt="What should this flat cost? A model that prices Bengaluru homes from their area, rooms and neighbourhood. Bars show median rupees per square foot, from 14,000 in Rajaji Nagar to 2,700 in Chandapura." width="100%">
</p>

Give this app a floor area, a bedroom count and a neighbourhood, and it estimates what the home would sell for. It covers the whole path of a small machine learning project: clean the data, compare models, save the winner and serve it as a web app.

Made for Module 5 of a data science course: model selection, deployment and monitoring.

<p align="center">
  <img src="docs/images/estimate.webp" alt="The app estimating a two-bedroom, 1,200 square foot home in Whitefield, with the model and its test error beside the price." width="100%">
</p>

## Run it

You need Python 3.12.

```bash
git clone https://github.com/francisreubenr-rvu/bengaluru-house-price-app.git
cd bengaluru-house-price-app
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The trained model is included, so you can skip training. To build it again, run `python train_model.py`.

## How the model was chosen

```mermaid
flowchart LR
    A[13,320 listings] --> B[Clean units,<br/>drop impossible homes]
    B --> C[10,579 listings,<br/>198 locations]
    C --> D[Tune 5 models,<br/>5-fold validation]
    D --> E[Refit the winner<br/>on all of it]
    E --> F[Streamlit app]
```

| Model | Error in validation | R² in validation | Error on held-out homes | R² on held-out homes |
|---|---|---|---|---|
| **Gradient boosting** (chosen) | **84.75** | **0.497** | 103.59 | 0.569 |
| Random forest | 85.95 | 0.488 | 100.46 | 0.595 |
| Ridge | 96.42 | 0.359 | 134.82 | 0.270 |
| Lasso | 96.43 | 0.358 | 134.75 | 0.271 |
| Linear regression | 96.45 | 0.358 | 134.77 | 0.271 |

Errors are RMSE in lakhs of rupees. The choice uses validation only, so the held-out column stays an honest check, even though random forest does slightly better there.

**What to make of it.** The model explains a little over half of the price differences on homes it hasn't seen, and it misses by about 31 lakhs on average. Expensive homes pull that number up. Treat an estimate as a starting point, not a valuation.

<details>
<summary><b>What cleaning does</b></summary>

- Turns ranges and other units (square metres, square yards, acres, cents, guntha, perch, grounds) into square feet.
- Drops homes with more than two extra bathrooms, or under 300 square feet per bedroom.
- In places with 10 or more listings, drops prices per square foot more than one standard deviation from the average.
- Groups places with fewer than 10 listings as `other`.

</details>

## Files

```text
app.py                                the web app
train_model.py                        cleaning, comparison and export
data/bengaluru_house_data.csv         the raw listings, from Kaggle
banglore_home_prices_model.pickle     the trained model
columns.json, metrics.json            its inputs and its scores, used by the app
docs/                                 deployment guide and pictures
```

[docs/deployment.md](docs/deployment.md) explains how to put it online and what to watch once it's there.

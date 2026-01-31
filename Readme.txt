Chat-based House Price Estimator.


User (Chat)
   ↓
n8n Agent
   ↓
House Price API (your ML model)
   ↓
Prediction
   ↓
n8n
   ↓
User (Chat reply)


What does your system do?
ans-It exposes a machine-learning model as an API.
Given house features (area, bedrooms, amenities, etc.),
it predicts an estimated house price in real time.




Manager (Browser / Chat)
        ↓
     n8n Cloud (public link)
        ↓
   HTTP Request node
        ↓
   ngrok URL → FastAPI
        ↓
   ML Model predicts price
        ↓
   n8n formats response
        ↓
   Manager sees result



System flow:

n8n Webhook receives user input

n8n HTTP Request forwards data to ML API

FastAPI:

preprocesses

runs ML model

Prediction returned

n8n formats response

User gets reply
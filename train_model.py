import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# Training examples: (description, category)
data = [
    # Food
    ("swiggy dinner", "Food"), ("zomato order biryani", "Food"),
    ("groceries from supermarket", "Food"), ("lunch at restaurant", "Food"),
    ("tea and snacks", "Food"), ("pizza party", "Food"),
    ("milk and vegetables", "Food"), ("breakfast idli", "Food"),
    ("coffee at cafe", "Food"), ("fruits market", "Food"),
    ("dominos pizza", "Food"), ("hotel dinner", "Food"),
    # Transport
    ("uber ride", "Transport"), ("ola cab", "Transport"),
    ("petrol for bike", "Transport"), ("bus ticket", "Transport"),
    ("auto fare", "Transport"), ("metro card recharge", "Transport"),
    ("train ticket", "Transport"), ("rapido bike taxi", "Transport"),
    ("diesel for car", "Transport"), ("flight ticket", "Transport"),
    ("parking fee", "Transport"), ("toll charges", "Transport"),
    # Shopping
    ("amazon order", "Shopping"), ("flipkart shoes", "Shopping"),
    ("new clothes", "Shopping"), ("myntra shirt", "Shopping"),
    ("mobile cover", "Shopping"), ("bag purchase", "Shopping"),
    ("watch from mall", "Shopping"), ("headphones", "Shopping"),
    ("jeans and tshirt", "Shopping"), ("gift for friend", "Shopping"),
    ("makeup items", "Shopping"), ("slippers", "Shopping"),
    # Bills
    ("electricity bill", "Bills"), ("mobile recharge", "Bills"),
    ("wifi bill", "Bills"), ("water bill", "Bills"),
    ("house rent", "Bills"), ("gas cylinder", "Bills"),
    ("dth recharge", "Bills"), ("insurance premium", "Bills"),
    ("broadband payment", "Bills"), ("loan emi", "Bills"),
    ("postpaid bill", "Bills"), ("maintenance charges", "Bills"),
    # Entertainment
    ("movie ticket", "Entertainment"), ("netflix subscription", "Entertainment"),
    ("spotify premium", "Entertainment"), ("pvr cinema", "Entertainment"),
    ("game purchase", "Entertainment"), ("amusement park", "Entertainment"),
    ("youtube premium", "Entertainment"), ("concert pass", "Entertainment"),
    ("hotstar subscription", "Entertainment"), ("bowling with friends", "Entertainment"),
    ("trip to beach", "Entertainment"), ("music festival", "Entertainment"),
    # Health
    ("doctor consultation", "Health"), ("medicines", "Health"),
    ("pharmacy", "Health"), ("hospital bill", "Health"),
    ("gym membership", "Health"), ("dental checkup", "Health"),
    ("blood test", "Health"), ("eye checkup", "Health"),
    ("vitamin tablets", "Health"), ("yoga class fee", "Health"),
    ("medical store", "Health"), ("health checkup", "Health"),
    # Education
    ("college fee", "Education"), ("exam fee", "Education"),
    ("books purchase", "Education"), ("online course", "Education"),
    ("udemy course", "Education"), ("tuition fee", "Education"),
    ("stationery", "Education"), ("notebooks and pens", "Education"),
    ("coaching class", "Education"), ("library fee", "Education"),
    ("project printout", "Education"), ("certification exam", "Education"),
    # Other
    ("donation", "Other"), ("miscellaneous", "Other"),
    ("lent to friend", "Other"), ("bank charges", "Other"),
    ("temple offering", "Other"), ("courier charges", "Other"),
    ("salary", "Other"), ("pocket money", "Other"),
    ("cash withdrawal", "Other"), ("birthday cash gift", "Other"),
    ("repair work", "Other"), ("unknown expense", "Other"),
    # More Food
    ("food", "Food"), ("lunch", "Food"), ("dinner", "Food"), ("breakfast", "Food"),
    ("snacks", "Food"), ("restaurant bill", "Food"), ("vegetables", "Food"),
    ("grocery shopping", "Food"), ("kfc burger", "Food"), ("ice cream", "Food"),
    # More Transport
    ("transport", "Transport"), ("travel", "Transport"), ("fuel", "Transport"),
    ("petrol", "Transport"), ("bus fare", "Transport"), ("cab fare", "Transport"),
    ("taxi", "Transport"), ("commute to college", "Transport"), ("bike service", "Transport"),
    ("railway ticket", "Transport"),
    # More Shopping
    ("shopping", "Shopping"), ("clothes", "Shopping"), ("shoes", "Shopping"),
    ("online shopping", "Shopping"), ("mall purchase", "Shopping"), ("electronics", "Shopping"),
    ("furniture", "Shopping"), ("accessories", "Shopping"),
    # More Bills
    ("bill", "Bills"), ("rent", "Bills"), ("recharge", "Bills"),
    ("electricity", "Bills"), ("internet bill", "Bills"), ("phone bill", "Bills"),
    ("emi payment", "Bills"), ("credit card bill", "Bills"),
    # More Entertainment
    ("movie", "Entertainment"), ("entertainment", "Entertainment"), ("netflix", "Entertainment"),
    ("games", "Entertainment"), ("outing with friends", "Entertainment"), ("party", "Entertainment"),
    # More Health
    ("health", "Health"), ("medicine", "Health"), ("doctor", "Health"),
    ("hospital", "Health"), ("gym", "Health"), ("tablets", "Health"),
    # More Education
    ("education", "Education"), ("books", "Education"), ("course fee", "Education"),
    ("college", "Education"), ("fees", "Education"), ("exam", "Education"),
    # More Other
    ("other", "Other"), ("misc", "Other"), ("gift", "Other"), ("charity", "Other"),


]

texts = [d[0] for d in data]
labels = [d[1] for d in data]

# Split into training data (80%) and testing data (20%)
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# TF-IDF turns text into numbers, Logistic Regression learns the categories
model = make_pipeline(
TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True),
    LogisticRegression(max_iter=1000, C=10),
)
model.fit(X_train, y_train)

# Check how good the model is
predictions = model.predict(X_test)
print("Accuracy on test data:", round(accuracy_score(y_test, predictions) * 100, 1), "%")

# Train again on ALL data, then save the model
model.fit(texts, labels)
joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")

# Quick test
for sample in ["swiggy lunch", "uber to office", "electricity bill march", "movie with friends"]:
    print(sample, "->", model.predict([sample])[0])
from flask import Flask, render_template, request, redirect, session
import sqlite3
import joblib
from datetime import date
from sklearn.linear_model import LinearRegression
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "mysecretkey123"

# Load the trained AI model (made by train_model.py)
model = joblib.load("model.pkl")


# ---------- DATABASE SETUP ----------
def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL,
            amount REAL NOT NULL,
            description TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS budgets (
            user_id INTEGER PRIMARY KEY,
            amount REAL NOT NULL
        )
    """)

    # add new columns to an existing table (keeps old data)
    cursor.execute("PRAGMA table_info(transactions)")
    columns = [col[1] for col in cursor.fetchall()]
    if "category" not in columns:
        cursor.execute("ALTER TABLE transactions ADD COLUMN category TEXT DEFAULT 'Other'")
    if "date" not in columns:
        cursor.execute("ALTER TABLE transactions ADD COLUMN date TEXT")
    cursor.execute("UPDATE transactions SET date = date('now') WHERE date IS NULL")

    conn.commit()
    conn.close()


init_db()


# ---------- AUTH ROUTES ----------

@app.route("/")
def home():
    return redirect("/login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        hashed_pw = generate_password_hash(password)

        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, hashed_pw)
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return "Email already registered. <a href='/register'>Try again</a>"
        conn.close()
        return redirect("/login")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user[3], password):
            session["user_id"] = user[0]
            session["name"] = user[1]
            return redirect("/dashboard")
        else:
            return "Invalid email or password. <a href='/login'>Try again</a>"

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ---------- TRANSACTION ROUTES ----------

@app.route("/add-transaction", methods=["POST"])
def add_transaction():
    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]
    t_type = request.form["type"]
    amount = float(request.form["amount"])
    description = request.form.get("description", "")
    category = request.form.get("category", "Auto")
    t_date = request.form.get("date") or date.today().isoformat()

    # Income gets its own category; AI predicts the category for expenses
    if t_type == "income":
        category = "Income"
    elif category == "Auto":
        if description.strip():
            category = model.predict([description])[0]
        else:
            category = "Other"

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO transactions (user_id, type, amount, description, category, date) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, t_type, amount, description, category, t_date)
    )
    conn.commit()
    conn.close()

    return redirect("/dashboard")


@app.route("/delete-transaction/<int:t_id>", methods=["POST"])
def delete_transaction(t_id):
    if "user_id" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM transactions WHERE id = ? AND user_id = ?",
        (t_id, session["user_id"])
    )
    conn.commit()
    conn.close()

    return redirect("/dashboard")


@app.route("/edit-transaction/<int:t_id>", methods=["GET", "POST"])
def edit_transaction(t_id):
    if "user_id" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    if request.method == "POST":
        t_type = request.form["type"]
        amount = float(request.form["amount"])
        description = request.form.get("description", "")
        category = request.form.get("category", "Other")
        t_date = request.form.get("date")
        cursor.execute(
            "UPDATE transactions SET type = ?, amount = ?, description = ?, category = ?, date = ? WHERE id = ? AND user_id = ?",
            (t_type, amount, description, category, t_date, t_id, session["user_id"])
        )
        conn.commit()
        conn.close()
        return redirect("/dashboard")

    cursor.execute(
        "SELECT id, type, amount, description, category, date FROM transactions WHERE id = ? AND user_id = ?",
        (t_id, session["user_id"])
    )
    transaction = cursor.fetchone()
    conn.close()

    if transaction is None:
        return redirect("/dashboard")

    return render_template("edit.html", t=transaction)


# ---------- BUDGET ROUTE ----------

@app.route("/set-budget", methods=["POST"])
def set_budget():
    if "user_id" not in session:
        return redirect("/login")

    amount = float(request.form["budget"])

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO budgets (user_id, amount) VALUES (?, ?)",
        (session["user_id"], amount)
    )
    conn.commit()
    conn.close()

    return redirect("/dashboard")


# ---------- DASHBOARD ----------

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM transactions WHERE user_id = ? AND type = 'income'",
        (user_id,)
    )
    income = cursor.fetchone()[0]

    cursor.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM transactions WHERE user_id = ? AND type = 'expense'",
        (user_id,)
    )
    expenses = cursor.fetchone()[0]

    cursor.execute(
        "SELECT id, type, amount, description, category, date FROM transactions WHERE user_id = ? ORDER BY id DESC",
        (user_id,)
    )
    history = cursor.fetchall()

    cursor.execute(
        "SELECT category, SUM(amount) FROM transactions WHERE user_id = ? AND type = 'expense' GROUP BY category",
        (user_id,)
    )
    category_data = cursor.fetchall()
    chart_labels = [row[0] for row in category_data]
    chart_values = [row[1] for row in category_data]

    cursor.execute("SELECT amount FROM budgets WHERE user_id = ?", (user_id,))
    budget_row = cursor.fetchone()
    budget = budget_row[0] if budget_row else 0

    # total expenses per month, e.g. ("2026-12", 65000)
    cursor.execute(
        "SELECT substr(date, 1, 7), SUM(amount) FROM transactions "
        "WHERE user_id = ? AND type = 'expense' GROUP BY substr(date, 1, 7) ORDER BY substr(date, 1, 7)",
        (user_id,)
    )
    monthly = cursor.fetchall()

    conn.close()

    balance = income - expenses
    budget_percent = round(expenses / budget * 100, 1) if budget > 0 else 0

    # ---------- AI INSIGHTS ----------
    insights = []
    if expenses > 0 and category_data:
        top = max(category_data, key=lambda r: r[1])
        share = round(top[1] / expenses * 100)
        insights.append(f"Your highest spending category is {top[0]} (₹{top[1]:.0f}, {share}% of your expenses).")
    if income > 0:
        savings_rate = round((income - expenses) / income * 100)
        if savings_rate < 0:
            insights.append("Your expenses are higher than your income. Try to reduce your spending.")
        elif savings_rate < 20:
            insights.append(f"You saved {savings_rate}% of your income. Try to save at least 20%.")
        else:
            insights.append(f"Great job! You saved {savings_rate}% of your income.")
    if budget > 0 and budget_percent >= 100:
        insights.append("You have crossed your monthly budget. Review your spending.")
    elif budget > 0 and budget_percent >= 80:
        insights.append("You are close to your monthly budget limit.")
    if not insights:
        insights.append("Add some transactions to see insights.")

    # ---------- SPENDING FORECAST (Linear Regression) ----------
    forecast = None
    forecast_month = ""
    forecast_note = ""
    if len(monthly) >= 3:
        X = [[i] for i in range(len(monthly))]
        y = [row[1] for row in monthly]
        lr = LinearRegression().fit(X, y)
        forecast = max(round(float(lr.predict([[len(monthly)]])[0]), 2), 0)

        last_year, last_month = map(int, monthly[-1][0].split("-"))
        if last_month == 12:
            forecast_month = f"{last_year + 1}-01"
        else:
            forecast_month = f"{last_year}-{last_month + 1:02d}"
    else:
        forecast_note = (
            f"Not enough data yet. You have expenses from {len(monthly)} month(s). "
            "Add expenses from at least 3 different months to see a forecast."
        )

    return render_template(
        "dashboard.html",
        income=income,
        expenses=expenses,
        balance=balance,
        history=history,
        chart_labels=chart_labels,
        chart_values=chart_values,
        budget=budget,
        budget_percent=budget_percent,
        insights=insights,
        forecast=forecast,
        forecast_month=forecast_month,
        forecast_note=forecast_note,
        name=session.get("name", "")
    )


if __name__ == "__main__":
    app.run(debug=True)
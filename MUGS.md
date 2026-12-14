# Task 3 – NLP Ticket Classification

## 1. Model Performance

The ticket classification model uses TF-IDF and Multinomial Naive Bayes to classify customer support tickets into four categories: billing, installation, no_connection and slow_speed.

- Accuracy: 96.7%
- Macro F1 Score: 96.3%

## 2. Confusion Matrix

Category order: billing, installation, no_connection, slow_speed.

| Actual / Predicted | Billing | Installation | No Connection | Slow Speed |
|---|---:|---:|---:|---:|
| Billing | 17 | 0 | 0 | 0 |
| Installation | 1 | 10 | 1 | 0 |
| No Connection | 0 | 0 | 16 | 0 |
| Slow Speed | 0 | 0 | 0 | 15 |

The model correctly classified 58 out of 60 test tickets.

## 3. # Task 3 - NLP Ticket Classification

| Category | Top 5 words |
|---|---|
| Billing | bill, for, but, payment, month |
| Installation | new, connection, installation, to, new connection |
| No Connection | internet, no, no internet, since, working |
| Slow Speed | slow, speed, very, the, mbps |

## 4. Misclassified Ticket and Explanation

**Example 1:**

- Ticket: "hello bill paid, please activate connection soon kindly do the needful"
- Actual category: installation
- Predicted category: no_connection

**Example 2:**

- Ticket: "bill paid, please activate connection soon"
- Actual category: installation
- Predicted category: billing

The model confused these tickets because they contain words such as "bill" and "paid", which are commonly associated with billing complaints. However, the customer's actual request is to activate a new connection. This shows that the model sometimes struggles to understand the complete meaning of a sentence.

## 5. Importance of Needs Human

The needs_human option is important because some customer messages may be too short, unclear or written in Tamil script.

The current model mainly supports English letters and numbers. Tamil characters are converted into spaces during text cleaning. Therefore, the model may not understand the original meaning.

When prediction confidence is below 0.50, the system returns needs_human and sends the ticket to a support agent.

This prevents uncertain predictions from being treated as reliable decisions and allows a human to understand the customer's actual problem.
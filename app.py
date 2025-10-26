import flask

app = flask.Flask(__name__)

@app.route('/')
def lock_in():
    return "<p>Im so locked in!</p>"

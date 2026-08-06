from triago_experiment_manager.report_viewer import html_to_readable_text


def test_html_to_readable_text_preserves_report_sections_and_values():
    html = """
    <html><body>
      <h1>TRIAGo participant report — P0001</h1>
      <section><h2>User data</h2>
        <table><tr><th>Age</th><td>29</td></tr></table>
      </section>
      <section><h2>Post-trial notes</h2>
        <p>Participant reported a short force spike.</p>
      </section>
    </body></html>
    """
    text = html_to_readable_text(html)
    assert "TRIAGo participant report — P0001" in text
    assert "User data" in text
    assert "Age" in text
    assert "29" in text
    assert "Post-trial notes" in text
    assert "Participant reported a short force spike." in text

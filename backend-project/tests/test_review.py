"""Exercise real Flask routes. Stub model, databases and native extraction imports."""
import io
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from evidence import find_evidence

TEXT = "Introduction. " * 550 + "The telescope measured helium in Orion."


def load_service():
    modules = {name: MagicMock() for name in (
        'torch', 'torch.cuda', 'transformers', 'PyPDF2', 'docx', 'chromadb',
        'pymongo', 'pdf2image', 'pytesseract', 'fitz')}
    spec = importlib.util.spec_from_file_location("research_test", Path(__file__).parents[1] / "app.py")
    service = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.dict(os.environ, APP_SECRET="test"*12):
        spec.loader.exec_module(service)
    service.app.testing = True
    return service


class Contract(unittest.TestCase):
    def setUp(self):
        self.s = load_service()
        self.client = self.s.app.test_client()
        # A generic MagicMock would alias both db["users"] and db["History"].
        self.s.users_collection = MagicMock()
        self.s.history_collection = MagicMock()
        self.s.db = {"users":self.s.users_collection, "History":self.s.history_collection}
        self.s.users_collection.find_one.return_value = {"user_id":"owner"}
        self.s.history_collection.find_one.return_value = {"doc_id":"doc"}
        self.s.collection.get.return_value = {"documents":[TEXT]}
        self.s.generate_response = MagicMock(return_value="helium")
        self.auth = {"Authorization":"Bearer "+self.s.sessions.dumps(["owner",0])}
        self.query = {"question":"What telescope measured helium?", "doc_id":"doc"}

    def test_session_required(self):
        for route in ['/history','/document/doc','/summary-progress/doc']:
            self.assertEqual(self.client.get(route).status_code,401)
        self.assertEqual(self.client.delete('/delete-account',json={'user_id':'owner'}).status_code,401)
        self.s.history_collection.delete_many.assert_not_called()

    def test_password_version_revokes_session(self):
        self.s.users_collection.find_one.return_value = {"user_id":"owner","session_version":1}
        self.assertEqual(self.client.get('/history',headers=self.auth).status_code,401)

    def test_reject_client_identity(self):
        self.assertEqual(self.client.get('/history?user_id=other', headers=self.auth).status_code,403)

    def test_ownership_precedes_model_or_progress_write(self):
        self.s.history_collection.find_one.return_value = None
        for route in ['/ask','/generate_summary']:
            self.assertEqual(self.client.post(route, headers=self.auth, json=self.query).status_code,404)
        self.s.history_collection.update_one.assert_not_called()
        self.s.collection.get.assert_not_called()

    def test_matching_late_passage(self):
        r = self.client.post('/ask', headers=self.auth, json=self.query)
        self.assertEqual(r.status_code,200)
        self.assertEqual(self.s.collection.get.call_args.kwargs["where"], {"user_id":"owner"})
        self.assertEqual(r.headers["Cache-Control"],"no-store")
        e = r.json['evidence']
        self.assertGreater(e["start"],5000)
        self.assertIn('helium',self.s.generate_response.call_args.args[0])
        self.assertEqual(TEXT[e["start"]:e["end"]], e["excerpt"])

    def test_unrelated_abstention(self):
        r = self.client.post('/ask',headers=self.auth,json={**self.query,"question":"potatoes?"})
        self.assertTrue(r.json["abstained"])
        self.s.generate_response.assert_not_called()

    def test_temp_upload_cleanup_and_ownership(self):
        with TemporaryDirectory() as folder:
            self.s.app.config['UPLOAD_FOLDER'] = folder
            res = self.client.post('/summarize', headers=self.auth,
                data={"file": (io.BytesIO(b"paper text"), "paper.txt")})
            self.assertEqual(res.status_code,200)
            self.assertEqual(self.s.collection.add.call_args.kwargs["metadatas"][0]["user_id"],"owner")
            self.assertEqual(os.listdir(folder), [])

    def test_rollback_orphan_on_history_failure(self):
        self.s.history_collection.insert_one.side_effect = RuntimeError('fixture')
        response = self.client.post('/summarize', headers=self.auth,
            data={"file":(io.BytesIO(b"paper text"),"paper.txt")})
        self.assertEqual(response.status_code,500)
        self.s.collection.delete.assert_called_once_with(ids=self.s.collection.add.call_args.kwargs['ids'])

    def test_signup_issues_bearer(self):
        self.s.users_collection.find_one.return_value = None
        res = self.client.post('/signup',json=dict(name="A",email="a@example.org",password="synthetic-pass"))
        self.assertEqual(self.s.sessions.loads(res.json["token"]),[res.json["user_id"],0])

    def test_empty_or_stopword_only(self):
        self.assertIsNone(find_evidence(TEXT,"what was the"))
        self.assertIsNone(find_evidence("","helium"))

"""Test UI data and callback state on CPU, without starting Gradio or a model."""
import importlib.util
import os
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from resolveai.agent import Agent
from resolveai.inference import RuleBackend
from resolveai.policies import load_policies
from resolveai.sandbox import list_customers, list_customer_orders, open_sandbox_db
from resolveai.sandbox_ui import order_dashboard, starter_messages
from resolveai.tools import ToolContext, check_eligibility


class SandboxPresentationTests(unittest.TestCase):
    def setUp(self):
        self.conn = open_sandbox_db()
        self.addCleanup(self.conn.close)
        self.pol = load_policies()

    def test_dashboard_and_suggestions_for_every_account(self):
        for customer in list_customers(self.conn):
            cid = customer['customer_id']
            ctx = ToolContext(self.conn, cid, self.pol)
            expected = {o['order_id'] for o in list_customer_orders(self.conn, cid)}
            self.assertEqual(set(re.findall(r'ORD-\d{4}', order_dashboard(ctx))), expected)
            suggestions = starter_messages(ctx)
            self.assertEqual(len(suggestions), 4)
            for i, text in enumerate(suggestions):
                ids = re.findall(r'ORD-\d{4}', text)
                self.assertTrue(set(ids) <= expected)
                if ids and i:
                    verdict = check_eligibility(ctx, ids[0], {1:'cancel',2:'replace',3:'refund'}[i])
                    self.assertIn(verdict['outcome'], {'eligible','pending_review'} if i == 3 else {'eligible'})
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0], 0)

    def test_updates_after_confirmed_cancellation(self):
        agent = Agent(RuleBackend())
        session = agent.start_session(self.conn, 'CUS-078')
        self.addCleanup(session.ctx.conn.close)
        message = starter_messages(session.ctx)[1]
        oid = re.search(r'ORD-\d{4}', message).group()
        reply = agent.handle_message(session, message)
        self.assertEqual(reply.kind, 'confirm')
        agent.confirm_pending(session, reply.pending.pending_id)
        row = next(o for o in list_customer_orders(session.ctx.conn, session.customer_id) if o['order_id'] == oid)
        self.assertEqual(row['status'], 'cancelled')
        self.assertNotIn(oid, starter_messages(session.ctx)[1])
        self.assertRegex(order_dashboard(session.ctx), rf'{oid}</th><td>[^<]+</td><td><span class="ra-order-status cancelled">Cancelled')

    def test_empty_and_html_escape(self):
        ctx = ToolContext(self.conn, 'UNKNOWN', self.pol)
        self.assertNotRegex(' '.join(starter_messages(ctx)), r'ORD-\d{4}')
        self.assertIn('0 orders', order_dashboard(ctx))
        ctx = ToolContext(self.conn, 'CUS-004', self.pol)
        order = list_customer_orders(self.conn, ctx.customer_id)[0]
        order['items'][0]['name'] = '<script>alert(1)</script>'
        html = order_dashboard(ctx, [order])
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)


class SandboxCallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Minimal UI update stand-in: verify callback contracts, not Gradio rendering.
        stub = types.ModuleType('gradio')
        stub.update = lambda **kwargs: kwargs
        stub.Error = ValueError
        spec = importlib.util.spec_from_file_location('_resolveai_ui_under_test', Path(__file__).resolve().parents[1] / 'app.py')
        cls.app = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'gradio': stub}), patch.dict(os.environ, {'RESOLVEAI_BACKEND':'rules'}):
            spec.loader.exec_module(cls.app)

    @classmethod
    def tearDownClass(cls):
        for session in cls.app.sessions.values():
            session.ctx.conn.close()
        cls.app.base_db.close()

    def test_load_switch_and_expired_outputs(self):
        app = self.app
        self.assertEqual(len(app.LABELS), 100)
        first = app.on_load(app.LABELS[77])
        self.assertEqual(len(first), 13)
        sid = first[0]
        self.assertIn('CUS-078', first[8])
        second = app.on_load(app.LABELS[98], sid)
        self.assertNotIn(sid, app.sessions)
        self.assertIn('CUS-099', second[8])
        self.assertEqual(len(app.on_send(sid, 'hello', [])), 12)
        self.assertEqual(len(app.on_confirm(sid, [])), 11)
        self.assertEqual(len(app.on_cancel(sid, [])), 11)
        self.assertFalse(app.on_send(sid, 'hello', [])[5]['visible'])

    def test_send_confirm_and_refresh(self):
        app = self.app
        initial = app.on_load(app.LABELS[77])
        sid = initial[0]
        message = app.starter_text(sid, 1)
        self.assertEqual(message, initial[10]['value'])
        oid = re.search(r'ORD-\d{4}', message).group()
        result = app.on_send(sid, message, [])
        self.assertEqual(len(result), 12)
        self.assertTrue(result[5]['visible'])
        done = app.on_confirm(sid, result[0])
        self.assertEqual(len(done), 11)
        self.assertFalse(done[4]['visible'])
        self.assertRegex(done[6], rf'{oid}</th><td>[^<]+</td><td><span class="ra-order-status cancelled">Cancelled')
        self.assertEqual(len(app.sessions[sid].requests()), 1)
        self.assertNotIn(oid, app.starter_text(sid, 1))


if __name__ == '__main__':
    unittest.main()

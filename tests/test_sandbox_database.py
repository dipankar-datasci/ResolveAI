"""CPU-only regression and integrity tests for the expanded demo store."""
import unittest
from datetime import date
from resolveai import db
from resolveai.agent import Agent
from resolveai.inference import RuleBackend
from resolveai.policies import load_policies
from resolveai.sandbox import open_sandbox_db, list_customers, list_customer_orders
from resolveai.seed_db import open_demo_db
from resolveai.tools import ToolContext, check_eligibility, check_payment, get_order_details, run_tool


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.conn = open_sandbox_db()
        self.addCleanup(self.conn.close)
        self.pol = load_policies()

    def test_counts_and_order_distribution(self):
        for table, expected in [('customers', 100), ('orders', 1000), ('products', 50), ('payments', 1099), ('requests', 0), ('tickets', 0)]:
            self.assertEqual(self.conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], expected, table)
        counts = self.conn.execute('SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id').fetchall()
        self.assertEqual(len(counts), 100)
        self.assertTrue(all(r[1] == 10 for r in counts))

    def test_integrity_dates_and_payments(self):
        self.assertEqual(self.conn.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
        self.assertEqual(self.conn.execute('PRAGMA foreign_key_check').fetchall(), [])
        for r in self.conn.execute('SELECT * FROM orders'):
            ordered = date.fromisoformat(r['order_date'])
            self.assertLessEqual(ordered, self.pol.today)
            for key in ('shipped_date', 'delivery_date'):
                if r[key]:
                    self.assertLessEqual(ordered, date.fromisoformat(r[key]))
                    self.assertLessEqual(date.fromisoformat(r[key]), self.pol.today)
            if r['delivery_date'] and r['shipped_date']:
                self.assertLessEqual(r['shipped_date'], r['delivery_date'])
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM orders o WHERE NOT EXISTS (SELECT 1 FROM payments p WHERE p.order_id=o.order_id)').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM orders o WHERE NOT EXISTS (SELECT 1 FROM order_items i WHERE i.order_id=o.order_id)').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('''SELECT COUNT(*) FROM payments p WHERE is_duplicate=1 AND NOT EXISTS
          (SELECT 1 FROM payments q WHERE q.order_id=p.order_id AND q.is_duplicate=0 AND q.status='captured' AND q.amount_paise=p.amount_paise)''').fetchone()[0], 0)

    def test_original_fixtures_preserved(self):
        old = open_demo_db()
        self.addCleanup(old.close)
        for table, key in [('customers','customer_id'), ('products','product_id'), ('orders','order_id'), ('payments','payment_id')]:
            for row in old.execute(f'SELECT * FROM {table}'):
                self.assertEqual(tuple(row), tuple(self.conn.execute(f'SELECT * FROM {table} WHERE {key}=?', (row[key],)).fetchone()))
        for row in old.execute('SELECT * FROM order_items'):
            self.assertEqual(tuple(row), tuple(self.conn.execute('SELECT * FROM order_items WHERE order_id=? AND product_id=?', (row['order_id'], row['product_id'])).fetchone()))
        self.assertEqual(old.execute('SELECT COUNT(*) FROM orders').fetchone()[0], 14)

    def test_reproducibility(self):
        second = open_sandbox_db()
        self.addCleanup(second.close)
        self.assertEqual(list(self.conn.iterdump()), list(second.iterdump()))

    def test_customer_dashboard_and_tool_ownership(self):
        self.assertEqual(len(list_customers(self.conn)), 100)
        for customer in list_customers(self.conn):
            cid = customer['customer_id']
            context = ToolContext(self.conn, cid, self.pol)
            orders = list_customer_orders(self.conn, cid)
            self.assertEqual(len(orders), 10)
            for order in orders:
                details = get_order_details(context, order['order_id'])
                self.assertTrue(details['ok'])
                self.assertEqual(details['status'], order['status'])
                self.assertEqual(details['items'], order['items'])
        cid = 'CUS-097'
        context = ToolContext(self.conn, cid, self.pol)
        foreign = list_customer_orders(self.conn, 'CUS-098')[0]['order_id']
        expected = {'ok': False, 'error': 'order_not_found'}
        self.assertEqual(get_order_details(context, foreign), expected)
        self.assertEqual(check_payment(context, foreign), expected)
        self.assertEqual(check_eligibility(context, foreign, 'cancel'), expected)
        self.assertEqual(list_customer_orders(self.conn, 'UNKNOWN'), [])
        self.assertEqual(list_customer_orders(self.conn, "' OR 1=1 --"), [])

    def test_policy_coverage_for_new_accounts(self):
        reasons = {'cancel': set(), 'replace': set(), 'refund': set()}
        refund_outcomes = set()
        replacement_days = set()
        exact_threshold = False
        for n in range(4, 101):
            cid = f'CUS-{n:03d}'
            context = ToolContext(self.conn, cid, self.pol)
            for order in list_customer_orders(self.conn, cid):
                for action in reasons:
                    v = check_eligibility(context, order['order_id'], action)
                    self.assertTrue(v['ok'])
                    reasons[action].add(v['reason'])
                    if action == 'refund':
                        refund_outcomes.add(v['outcome'])
                        if v.get('amount_paise') == self.pol.refund_review_threshold_paise:
                            self.assertEqual(v['outcome'], 'eligible')
                            exact_threshold = True
                    if action == 'replace' and 'days_since_delivery' in v:
                        replacement_days.add(v['days_since_delivery'])
        self.assertTrue({'not_shipped_yet','already_shipped','already_delivered','already_cancelled'} <= reasons['cancel'])
        self.assertTrue({'within_window','window_expired','out_of_stock','not_delivered'} <= reasons['replace'])
        self.assertTrue({'duplicate_charge','amount_above_auto_limit','no_refund_basis','payment_not_captured','already_refunded'} <= reasons['refund'])
        self.assertEqual(refund_outcomes, {'eligible','ineligible','pending_review'})
        self.assertTrue({0, self.pol.replacement_window_days, self.pol.replacement_window_days+1} <= replacement_days)
        self.assertTrue(exact_threshold)

    def test_confirmation_and_session_isolation(self):
        cid = 'CUS-078'
        oid = next(o['order_id'] for o in list_customer_orders(self.conn, cid) if o['status']=='processing')
        agent = Agent(RuleBackend())  # verifies agent and tools, NOT fine-tuned LLM inference
        a, b = agent.start_session(self.conn, cid), agent.start_session(self.conn, cid)
        self.addCleanup(a.ctx.conn.close)
        self.addCleanup(b.ctx.conn.close)
        first = agent.handle_message(a, f'Please cancel {oid}')
        self.assertEqual(first.kind, 'confirm')
        self.assertEqual(a.requests(), [])
        pending_id = first.pending.pending_id
        agent.handle_message(a, 'yes')
        self.assertEqual(a.requests(), [])
        agent.confirm_pending(a, pending_id)
        self.assertEqual(len(a.requests()), 1)
        self.assertEqual(get_order_details(a.ctx, oid)['status'], 'cancelled')
        agent.confirm_pending(a, pending_id)
        self.assertEqual(len(a.requests()), 1)
        self.assertEqual(b.requests(), [])
        self.assertEqual(get_order_details(b.ctx, oid)['status'], 'processing')
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0], 0)

    def test_model_cannot_call_write_tool_directly(self):
        ctx = ToolContext(self.conn, 'CUS-078', self.pol)
        oid = list_customer_orders(self.conn, ctx.customer_id)[0]['order_id']
        result = run_tool(ctx, 'create_request', {'order_id': oid, 'action': 'cancel'}, from_model=True)
        self.assertFalse(result['ok'])
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()

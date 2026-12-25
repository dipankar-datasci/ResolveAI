"""CPU-only tests for the new verification views."""
import re
import unittest
from resolveai.policies import load_policies
from resolveai.sandbox import list_customer_orders, open_sandbox_db
from resolveai.sandbox_ui import order_dashboard, policy_reference
from resolveai.tools import ToolContext

class ProductEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.conn = open_sandbox_db()
        self.addCleanup(self.conn.close)
        self.pol = load_policies()

    def test_payments_stock_and_delivery_are_account_scoped(self):
        for cid in ('CUS-002','CUS-018','CUS-078','CUS-100'):
            ctx = ToolContext(self.conn, cid, self.pol)
            orders = list_customer_orders(self.conn, cid)
            result = order_dashboard(ctx)
            ids = {o['order_id'] for o in orders}
            self.assertEqual(set(re.findall(r'ORD-\d{4}', result)), ids)
            self.assertIn('Duplicate charge', result)
            self.assertIn('Expected delivery', result)
            self.assertIn('Available stock', result)
            for order in orders:
                for p in self.conn.execute('SELECT * FROM payments WHERE order_id=?',(order['order_id'],)):
                    self.assertIn(p['payment_id'], result)
                    self.assertIn(f"₹{p['amount_paise']//100:,}.{p['amount_paise']%100:02d}", result)
                    self.assertIn(p['status'].title(), result)
            foreign = list_customer_orders(self.conn, 'CUS-001')[0]
            self.assertNotIn(foreign['order_id'], order_dashboard(ctx, [foreign]))
        self.assertEqual(self.conn.execute('SELECT count(*) FROM requests').fetchone()[0],0)

    def test_policy_reference_uses_loaded_parameters(self):
        result = policy_reference(self.pol)
        self.assertIn(f'{self.pol.replacement_window_days} days', result)
        self.assertIn(f'₹{self.pol.refund_review_threshold_paise//100:,}.00', result)
        self.assertIn(self.pol.today.isoformat(), result)
        self.assertIn('Confirm button', result)

if __name__ == '__main__':
    unittest.main()

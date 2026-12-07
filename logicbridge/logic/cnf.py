"""AST -> CNF: eliminate →/↔/⊕, NNF, standardize apart, skolemize, drop ∀,
distribute ∨ over ∧, extract clauses (lists of literals)."""

import copy

from .formula import *


class CNFConverter:
    def __init__(self):
        self.skolem_counter = 0
        self.var_counter = 0

    def reset(self):
        self.skolem_counter = 0
        self.var_counter = 0

    def fresh_skolem(self, vars_in_scope):
        self.skolem_counter += 1
        return Func(f"sk{self.skolem_counter}", [Var(v) for v in vars_in_scope])

    # ---- eliminate →, ↔, ⊕ ----
    def eliminate_implications(self, node):
        if isinstance(node, Implies):
            return Or(Not(self.eliminate_implications(node.left)),
                      self.eliminate_implications(node.right))
        if isinstance(node, Iff):
            left = Implies(node.left, node.right)
            right = Implies(node.right, node.left)
            return And(self.eliminate_implications(left),
                       self.eliminate_implications(right))
        if isinstance(node, Xor):
            # A ⊕ B = (A ∧ ¬B) ∨ (¬A ∧ B)
            A = self.eliminate_implications(node.left)
            B = self.eliminate_implications(node.right)
            return Or(And(A, Not(B)), And(Not(A), B))
        if isinstance(node, Not):
            return Not(self.eliminate_implications(node.sub))
        if isinstance(node, And):
            return And(self.eliminate_implications(node.left),
                       self.eliminate_implications(node.right))
        if isinstance(node, Or):
            return Or(self.eliminate_implications(node.left),
                      self.eliminate_implications(node.right))
        if isinstance(node, (Forall, Exists)):
            return node.__class__(node.var, self.eliminate_implications(node.sub))
        return node

    # ---- push negation inward ----
    def to_nnf(self, node):
        if isinstance(node, Not):
            sub = node.sub
            if isinstance(sub, Not):
                return self.to_nnf(sub.sub)
            if isinstance(sub, And):
                return Or(self.to_nnf(Not(sub.left)), self.to_nnf(Not(sub.right)))
            if isinstance(sub, Or):
                return And(self.to_nnf(Not(sub.left)), self.to_nnf(Not(sub.right)))
            if isinstance(sub, Forall):
                return Exists(sub.var, self.to_nnf(Not(sub.sub)))
            if isinstance(sub, Exists):
                return Forall(sub.var, self.to_nnf(Not(sub.sub)))
            return Not(self.to_nnf(sub))
        if isinstance(node, And):
            return And(self.to_nnf(node.left), self.to_nnf(node.right))
        if isinstance(node, Or):
            return Or(self.to_nnf(node.left), self.to_nnf(node.right))
        if isinstance(node, (Forall, Exists)):
            return node.__class__(node.var, self.to_nnf(node.sub))
        return node

    # ---- give every quantifier a fresh variable name ----
    def standardize(self, node, used=None):
        if used is None:
            used = {}
        if isinstance(node, (Forall, Exists)):
            new = f"{node.var}_{self.var_counter}"
            self.var_counter += 1
            used = dict(used)
            used[node.var] = new
            return node.__class__(new, self.standardize(node.sub, used))
        if isinstance(node, Var):
            return Var(used[node.name]) if node.name in used else node
        if isinstance(node, Not):
            return Not(self.standardize(node.sub, used))
        if isinstance(node, And):
            return And(self.standardize(node.left, used), self.standardize(node.right, used))
        if isinstance(node, Or):
            return Or(self.standardize(node.left, used), self.standardize(node.right, used))
        if isinstance(node, Pred):
            return Pred(node.name, [self.standardize(a, used) for a in node.args])
        if isinstance(node, Func):
            return Func(node.name, [self.standardize(a, used) for a in node.args])
        return node

    # ---- skolemization ----
    def skolemize(self, node, scope=None):
        if scope is None:
            scope = []
        if isinstance(node, Forall):
            return Forall(node.var, self.skolemize(node.sub, scope + [node.var]))
        if isinstance(node, Exists):
            sk = self.fresh_skolem(scope)
            return self.skolemize(self.substitute(node.sub, node.var, sk), scope)
        if isinstance(node, And):
            return And(self.skolemize(node.left, scope), self.skolemize(node.right, scope))
        if isinstance(node, Or):
            return Or(self.skolemize(node.left, scope), self.skolemize(node.right, scope))
        if isinstance(node, Not):
            return Not(self.skolemize(node.sub, scope))
        if isinstance(node, Pred):
            return Pred(node.name, [self.skolemize(a, scope) for a in node.args])
        if isinstance(node, Func):
            return Func(node.name, [self.skolemize(a, scope) for a in node.args])
        return node

    def substitute(self, node, varname, term):
        if isinstance(node, Var) and node.name == varname:
            return copy.deepcopy(term)
        if isinstance(node, Pred):
            return Pred(node.name, [self.substitute(a, varname, term) for a in node.args])
        if isinstance(node, Func):
            return Func(node.name, [self.substitute(a, varname, term) for a in node.args])
        if isinstance(node, (And, Or)):
            return node.__class__(self.substitute(node.left, varname, term),
                                  self.substitute(node.right, varname, term))
        if isinstance(node, Not):
            return Not(self.substitute(node.sub, varname, term))
        # descend into nested quantifiers: otherwise in ∃x ∃y / ∃x ∀y the outer
        # x would stay a free Var and become universal after drop_quantifiers
        if isinstance(node, (Forall, Exists)):
            if node.var == varname:          # shadowed (not after standardize)
                return node
            return node.__class__(node.var, self.substitute(node.sub, varname, term))
        return node

    def drop_quantifiers(self, node):
        if isinstance(node, Forall):
            return self.drop_quantifiers(node.sub)
        if isinstance(node, And):
            return And(self.drop_quantifiers(node.left), self.drop_quantifiers(node.right))
        if isinstance(node, Or):
            return Or(self.drop_quantifiers(node.left), self.drop_quantifiers(node.right))
        if isinstance(node, Not):
            return Not(self.drop_quantifiers(node.sub))
        return node

    # ---- distribute ∨ over ∧ ----
    def distribute(self, A, B):
        if isinstance(A, And):
            return And(self.distribute(A.left, B), self.distribute(A.right, B))
        if isinstance(B, And):
            return And(self.distribute(A, B.left), self.distribute(A, B.right))
        return Or(A, B)

    def to_cnf_structure(self, node):
        if isinstance(node, And):
            return And(self.to_cnf_structure(node.left), self.to_cnf_structure(node.right))
        if isinstance(node, Or):
            return self.distribute(self.to_cnf_structure(node.left),
                                   self.to_cnf_structure(node.right))
        return node

    def convert(self, node):
        node = self.eliminate_implications(node)
        node = self.to_nnf(node)
        node = self.standardize(node)
        node = self.skolemize(node)
        node = self.drop_quantifiers(node)
        return self.to_cnf_structure(node)

    # ---- CNF AST -> list of clauses (list of literals) ----
    def extract_clauses(self, node):
        if isinstance(node, And):
            return self.extract_clauses(node.left) + self.extract_clauses(node.right)
        return [self.extract_literals(node)]

    def extract_literals(self, node):
        if isinstance(node, Or):
            return self.extract_literals(node.left) + self.extract_literals(node.right)
        return [node]

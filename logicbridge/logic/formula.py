# # AST classes

class Formula:
    pass


# Basic Terms

class Var(Formula):
    def __init__(self, name):
        self.name = name

    def __repr__(self): return f"Var({self.name})"

    def __eq__(self, other):
        return isinstance(other, Var) and self.name == other.name
        # return self is other

    def __hash__(self):
        return hash(("Var", self.name))
        # return id(self)


class Const(Formula):
    def __init__(self, name):
        self.name = name.lower()

    def __repr__(self): return f"Const({self.name})"

    def __eq__(self, other):
        return isinstance(other, Const) and self.name == other.name

    def __hash__(self):
        return hash(("Const", self.name))


class Func(Formula):
    def __init__(self, name, args):
        self.name = name
        self.args = args  # list of terms

    def __repr__(self):
        return f"Func({self.name}, {self.args})"

    def __eq__(self, other):
        return isinstance(other, Func) and self.name == other.name and self.args == other.args

    def __hash__(self):
        return hash(("Func", self.name, tuple(self.args)))


############################################################
# Predicates and logical connectives
############################################################

class Pred(Formula):
    def __init__(self, name, args):
        self.name = name
        self.args = args

    def __repr__(self): return f"Pred({self.name}, {self.args})"

    def __eq__(self, other):
        return isinstance(other, Pred) and self.name == other.name and self.args == other.args

    def __hash__(self):
        return hash(("Pred", self.name, tuple(self.args)))


class Not(Formula):
    def __init__(self, sub):
        self.sub = sub

    def __repr__(self): return f"Not({self.sub})"

    def __eq__(self, other):
        return isinstance(other, Not) and self.sub == other.sub

    def __hash__(self):
        return hash(("Not", self.sub))

# Binary connectives

class And(Formula):
    def __init__(self, l, r):
        self.left = l
        self.right = r

    def __repr__(self): return f"And({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, And) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("And", self.left, self.right))


class Or(Formula):
    def __init__(self, l, r):
        self.left = l
        self.right = r

    def __repr__(self): return f"Or({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, Or) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("Or", self.left, self.right))


class Xor(Formula):
    def __init__(self, l, r):
        self.left = l
        self.right = r

    def __repr__(self): return f"Xor({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, Xor) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("Xor", self.left, self.right))


class Implies(Formula):
    def __init__(self, l, r):
        self.left = l
        self.right = r

    def __repr__(self): return f"Implies({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, Implies) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("Implies", self.left, self.right))


class Iff(Formula):
    def __init__(self, l, r):
        self.left = l
        self.right = r

    def __repr__(self): return f"Iff({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, Iff) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("Iff", self.left, self.right))


class Eq(Formula):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __repr__(self): return f"Eq({self.left}, {self.right})"

    def __eq__(self, other):
        return isinstance(other, Eq) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(("Eq", self.left, self.right))


# Quantifiers

class Forall(Formula):
    def __init__(self, var, sub):
        self.var = var
        self.sub = sub

    def __repr__(self): return f"Forall({self.var}, {self.sub})"

    def __eq__(self, other):
        return isinstance(other, Forall) and self.var == other.var and self.sub == other.sub

    def __hash__(self):
        return hash(("Forall", self.var, self.sub))


class Exists(Formula):
    def __init__(self, var, sub):
        self.var = var
        self.sub = sub

    def __repr__(self): return f"Exists({self.var}, {self.sub})"

    def __eq__(self, other):
        return isinstance(other, Exists) and self.var == other.var and self.sub == other.sub

    def __hash__(self):
        return hash(("Exists", self.var, self.sub))

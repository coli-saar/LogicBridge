"""FOL string -> AST (PLY lexer/parser).

Accepts unicode (¬ ∧ ∨ ⊕ → ↔ ∀ ∃) and common ASCII spellings. A NAME is a
Var if some enclosing quantifier bound it, otherwise a Const.
"""

import re
import threading

import ply.lex as lex
import ply.yacc as yacc

from .formula import *


def normalize_symbols(s: str) -> str:
    replacements = [
        (' NOT ', ' ¬ '),
        (' not ', ' ¬ '),
        ('!', '¬'),
        ('~', '¬'),

        ('&&', '∧'),
        ('&', '∧'),

        ('||', '∨'),
        ('|', '∨'),

        (' xor ', ' ⊕ '),
        (' XOR ', ' ⊕ '),

        ('<->', '↔'),
        ('<=>', '↔'),
        ('->', '→'),
        ('=>', '→'),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


# ---------------------------------------------------------------- lexer
tokens = (
    'FUNCNAME',     # f(, g(
    'NAME',         # variables, constants, predicate names
    'LPAREN', 'RPAREN', 'COMMA',
    'NOT', 'AND', 'OR', 'XOR', 'IMPLIES', 'IFF', 'EQ',
    'FORALL', 'EXISTS'
)

t_LPAREN = r'\('
t_RPAREN = r'\)'
t_COMMA = r','

t_NOT = r'¬'
t_AND = r'∧'
t_OR = r'∨'
t_XOR = r'⊕'
t_IMPLIES = r'→'
t_IFF = r'↔'
t_EQ = r'='


def t_FORALL(t):
    r'∀'
    return t


def t_EXISTS(t):
    r'∃'
    return t


# FUNCNAME must come before NAME
def t_FUNCNAME(t):
    r'[\w][\w]*(?=\()'
    return t


def t_NAME(t):
    r'[\w][\w]*'
    return t


t_ignore = ' \t\r\n'


def t_error(t):
    print("Illegal character:", t.value[0])
    t.lexer.skip(1)


lexer = lex.lex()


# ---------------------------------------------------------------- parser
precedence = (
    ('right', 'IFF'),
    ('right', 'IMPLIES'),
    ('left', 'XOR'),
    ('left', 'OR'),
    ('left', 'AND'),
    ('right', 'NOT'),
)

# names bound by a quantifier seen so far in the current formula
var_scope_stack = []


def p_formula_quantifier(p):
    '''formula : quantifier scoped_name formula'''
    if p[1] == '∀':
        p[0] = Forall(p[2], p[3])
    else:
        p[0] = Exists(p[2], p[3])


def p_quantifier(p):
    '''quantifier : FORALL
                  | EXISTS'''
    p[0] = p[1]


def p_scoped_name(p):
    '''scoped_name : NAME'''
    var_scope_stack.append(p[1])
    p[0] = p[1]


def p_formula_not(p):
    '''formula : NOT formula'''
    p[0] = Not(p[2])


def p_formula_paren(p):
    '''formula : LPAREN formula RPAREN'''
    p[0] = p[2]


def p_formula_binary(p):
    '''formula : formula AND formula
               | formula OR formula
               | formula XOR formula
               | formula IMPLIES formula
               | formula IFF formula'''
    op = p[2]
    if op == '∧':
        p[0] = And(p[1], p[3])
    elif op == '∨':
        p[0] = Or(p[1], p[3])
    elif op == '⊕':
        p[0] = Xor(p[1], p[3])
    elif op == '→':
        p[0] = Implies(p[1], p[3])
    elif op == '↔':
        p[0] = Iff(p[1], p[3])


def p_formula_eq(p):
    """formula : term EQ term"""
    # the CNF converter and the clause layer only understand predicates:
    # equality is kept as an uninterpreted binary predicate (no equality axioms / paramodulation).
    p[0] = Pred("equals", [p[1], p[3]])


def p_formula_predicate(p):
    '''formula : FUNCNAME LPAREN args RPAREN'''
    p[0] = Pred(p[1], p[3])


def p_args_multi(p):
    '''args : term COMMA args'''
    p[0] = [p[1]] + p[3]


def p_args_single(p):
    '''args : term'''
    p[0] = [p[1]]


def p_term_function(p):
    '''term : FUNCNAME LPAREN args RPAREN'''
    p[0] = Func(p[1], p[3])


def p_term_name(p):
    '''term : NAME'''
    name = p[1]
    p[0] = Var(name) if name in var_scope_stack else Const(name)


def p_error(p):
    print("Syntax error:", p)
    raise ValueError("Parsing failed.")


parser = yacc.yacc(write_tables=False, debug=False)

# the PLY parser object and var_scope_stack are module globals, so two
# threads parsing at once corrupt each other.
_parse_lock = threading.Lock()


def normalize_quantifier_dot(s):
    return re.sub(r'([∀∃])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\.', r'\1\2 ', s)


def normalize_quantifier_paren(s):
    # in '∃d(Father(d, v))' the lexer would read 'd(' as a predicate name;
    # separate the variable from '('.
    return re.sub(r'([∀∃])\s*([a-zA-Z_][a-zA-Z0-9_]*)\(', r'\1\2 (', s)


def preprocess_fol_string(s):
    return normalize_quantifier_paren(normalize_quantifier_dot(s)).strip()


def parse_fol(text: str):
    global var_scope_stack
    with _parse_lock:
        var_scope_stack = []
        normalized = normalize_symbols(preprocess_fol_string(text))
        result = parser.parse(normalized, lexer=lexer)
        var_scope_stack = []
    return result

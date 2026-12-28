/* Exact scalar actor step. No fast-math, reassociation or fused operations.
 * Unsupported numeric inputs return None for the original Python implementation.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

static int number(PyObject *o, double *out) {
    if (!PyFloat_CheckExact(o) && !PyLong_CheckExact(o)) return 0;
    *out = PyFloat_AsDouble(o);
    if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
    return isfinite(*out);
}

static PyObject *step(PyObject *self, PyObject *args) {
    PyObject *rows, *centers;
    double station, speed, offset, width, dt, a, b, s0, headway;
    if (!PyArg_ParseTuple(args, "OddddOddddd", &rows, &station, &speed,
                         &offset, &width, &centers, &dt, &a, &b, &s0, &headway))
        return NULL;
    if (!PyTuple_CheckExact(rows) || !PyTuple_CheckExact(centers)) Py_RETURN_NONE;
    Py_ssize_t n = PyTuple_GET_SIZE(rows), lanes = PyTuple_GET_SIZE(centers);
    if (n < 1 || n > 128 || lanes < 1 || lanes > 16) Py_RETURN_NONE;
    if (!(isfinite(station) && fabs(station) <= 1e10 &&
          isfinite(speed) && speed >= 0 && speed <= 1e5 &&
          isfinite(offset) && fabs(offset) <= 1e5 &&
          isfinite(width) && width > 0 && width <= 1e5 &&
          isfinite(dt) && dt > 0 && dt <= 1 &&
          isfinite(a) && a >= 1e-6 && a <= 1e5 &&
          isfinite(b) && b >= 1e-6 && b <= 1e5 &&
          isfinite(s0) && s0 >= 0 && s0 <= 1e5 &&
          isfinite(headway) && headway >= 0 && headway <= 1e5)) Py_RETURN_NONE;
    double s[128], v[128], desired[128], center[16];
    long lane[128];
    for (Py_ssize_t j = 0; j < lanes; j++) {
        if (!number(PyTuple_GET_ITEM(centers, j), &center[j])) Py_RETURN_NONE;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *row = PyTuple_GET_ITEM(rows, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 4) Py_RETURN_NONE;
        PyObject *li = PyTuple_GET_ITEM(row, 0);
        if (!PyLong_CheckExact(li)) Py_RETURN_NONE;
        lane[i] = PyLong_AsLong(li);
        if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
        if (lane[i] < 0 || lane[i] >= lanes ||
            !number(PyTuple_GET_ITEM(row, 1), &s[i]) ||
            !number(PyTuple_GET_ITEM(row, 2), &v[i]) ||
            !number(PyTuple_GET_ITEM(row, 3), &desired[i]) ||
            fabs(s[i]) > 1e10 || v[i] < 0 || v[i] > 1e5 ||
            desired[i] < 0 || desired[i] > 1e5) Py_RETURN_NONE;
    }
    const double denominator = 2.0 * sqrt(a * b);
    PyObject *result = PyTuple_New(n);
    if (result == NULL) return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        Py_ssize_t leader = -1;
        /* Equivalent to stable station sort, including coincident actors.
         * The original tuple order breaks ties; no spatial-order assumption.
         */
        for (Py_ssize_t j = 0; j < n; j++) {
            if (lane[j] != lane[i] ||
                !(s[j] > s[i] || (s[j] == s[i] && j > i))) continue;
            if (leader < 0 || s[j] < s[leader] ||
                (s[j] == s[leader] && j < leader)) leader = j;
        }
        double gap = leader < 0 ? INFINITY : s[leader] - s[i];
        double lv = leader < 0 ? 0.0 : v[leader];
        const double delta = station - s[i];
        if (fabs(offset - center[lane[i]]) < width / 2 + 0.95 &&
            delta > 0 && delta < gap) { gap = delta; lv = speed; }
        double physical_gap = 1e6, closing = 0.0;
        if (isfinite(gap)) {
            physical_gap = gap - 4.43;
            if (!(physical_gap > 0.0)) physical_gap = 0.0;
            closing = v[i] - lv;
        }
        const double v0 = desired[i] > 1e-6 ? desired[i] : 1e-6;
        double dynamic = v[i] * headway + v[i] * closing / denominator;
        if (!(dynamic > 0.0)) dynamic = 0.0;
        const double star = s0 + dynamic;
        const double safe_gap = physical_gap > 1e-3 ? physical_gap : 1e-3;
        const double free_term = pow(v[i] / v0, 4.0);
        const double gap_term = pow(star / safe_gap, 2.0);
        double demand = a * (1.0 - free_term - gap_term);
        if (demand > a) demand = a;
        if (demand < -4.0 * b) demand = -4.0 * b;
        double velocity = v[i] + demand * dt;
        if (!(velocity > 0.0)) velocity = 0.0;
        const double position = s[i] + velocity * dt;
        PyObject *row = Py_BuildValue("(ddd)", position, velocity, demand);
        if (row == NULL) { Py_DECREF(result); return NULL; }
        PyTuple_SET_ITEM(result, i, row);
    }
    return result;
}

static PyObject *required(PyObject *row, const char *key) {
    PyObject *value = PyDict_GetItemString(row, key);
    if (value == NULL) PyErr_SetString(PyExc_KeyError, key);
    return value;
}

static PyObject *validated_actors(PyObject *self, PyObject *args) {
    PyObject *sequence, *actor_class;
    Py_ssize_t lanes;
    if (!PyArg_ParseTuple(args, "OnO", &sequence, &lanes, &actor_class)) return NULL;
    if (!PyTuple_CheckExact(sequence) && !PyList_CheckExact(sequence)) Py_RETURN_NONE;
    PyObject *seq = PySequence_Fast(sequence, "Actor sequence required");
    if (seq == NULL) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject *result = PyList_New(n);
    if (result == NULL) { Py_DECREF(seq); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *actor = PySequence_Fast_GET_ITEM(seq, i), *row = NULL;
        if (PyDict_CheckExact(actor)) row = Py_NewRef(actor);
        else if ((PyObject *)Py_TYPE(actor) == actor_class)
            row = PyObject_GetAttrString(actor, "__dict__");
        else { Py_DECREF(result); Py_DECREF(seq); Py_RETURN_NONE; }
        if (row == NULL) goto error;
        PyObject *id = required(row, "id");
        if (id == NULL) { Py_DECREF(row); goto error; }
        /* String subclasses retain their original Python truth semantics. */
        if (PyUnicode_Check(id) && !PyUnicode_CheckExact(id)) {
            Py_DECREF(row); Py_DECREF(result); Py_DECREF(seq); Py_RETURN_NONE;
        }
        if (!PyUnicode_CheckExact(id) || PyUnicode_GET_LENGTH(id) == 0) {
            Py_DECREF(row); PyErr_SetString(PyExc_ValueError, "Actor outside identity/lane frame"); goto error;
        }
        PyObject *lane = required(row, "lane");
        if (lane == NULL) { Py_DECREF(row); goto error; }
        int bad = !PyLong_CheckExact(lane);
        if (!bad) {
            PyObject *zero = PyLong_FromLong(0), *limit = PyLong_FromSsize_t(lanes);
            if (zero == NULL || limit == NULL) { Py_XDECREF(zero); Py_XDECREF(limit); Py_DECREF(row); goto error; }
            int negative = PyObject_RichCompareBool(lane, zero, Py_LT);
            int too_large = PyObject_RichCompareBool(lane, limit, Py_GE);
            Py_DECREF(zero); Py_DECREF(limit);
            if (negative < 0 || too_large < 0) { Py_DECREF(row); goto error; }
            bad = negative || too_large;
        }
        if (bad) {
            Py_DECREF(row); PyErr_SetString(PyExc_ValueError, "Actor outside identity/lane frame"); goto error;
        }
        const char *keys[] = {"station_m", "speed_mps", "desired_speed_mps"};
        for (int j = 0; j < 3; j++) {
            PyObject *value = required(row, keys[j]);
            if (value == NULL) { Py_DECREF(row); goto error; }
            if (!PyFloat_CheckExact(value) && !PyLong_CheckExact(value)) {
                Py_DECREF(row); PyErr_SetString(PyExc_ValueError, "Explicit finite numbers required"); goto error;
            }
            double v = PyFloat_AsDouble(value);
            if (PyErr_Occurred()) { Py_DECREF(row); goto error; }
            if (!isfinite(v)) {
                Py_DECREF(row); PyErr_SetString(PyExc_ValueError, "Explicit finite numbers required"); goto error;
            }
            if (v < 0) {
                Py_DECREF(row); PyErr_SetString(PyExc_ValueError, "Input outside declared domain"); goto error;
            }
        }
        PyList_SET_ITEM(result, i, row);
    }
    Py_DECREF(seq);
    return result;
error:
    Py_DECREF(result); Py_DECREF(seq); return NULL;
}

static PyMethodDef methods[] = {
    {"step", step, METH_VARARGS, "Compute one synchronous original IDM step."},
    {"validated_actors", validated_actors, METH_VARARGS, "Preserve strict complete endpoint actor checks."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_actor_motion_native", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__actor_motion_native(void) { return PyModule_Create(&module); }

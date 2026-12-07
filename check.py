import joblib
import numpy as np

model = joblib.load("fake_review_svm.joblib")

print("\nMODEL TYPE:")
print(type(model))

print("\nMODEL DETAILS:")
print(model)

print("\nMODEL STEPS:")
if hasattr(model, "steps"):
    for name, step in model.steps:
        print(f"\nStep: {name}")
        print("Type:", type(step))
        print(step)

print("\nFINAL ESTIMATOR:")
if hasattr(model, "_final_estimator"):
    print(model._final_estimator)

print("\nPREDICT METHOD:")
print(model.predict)

import joblib

path = "ml/models/turmeric_adulteration_svm.joblib"

print("Loading saved model...")
model = joblib.load(path)

print("\nMODEL TYPE:")
print(type(model))

print("\nMODEL DETAILS:")
print(model)

print("\nPIPELINE STEPS:")
if hasattr(model, "named_steps"):
    for name, step in model.named_steps.items():
        print(name, ":", type(step).__name__)
else:
    print("Not a sklearn Pipeline")

print("\nEXPECTED INPUT FEATURES:")
print(getattr(model, "n_features_in_", "Not available"))

print("\nMODEL CLASSES:")
print(getattr(model, "classes_", "Not available"))

if hasattr(model, "named_steps"):
    for name, step in model.named_steps.items():
        if hasattr(step, "n_features_in_"):
            print(name, "input features:", step.n_features_in_)
        if hasattr(step, "n_features_out_"):
            print(name, "output features:", step.n_features_out_)

print("\nINSPECTION COMPLETED")

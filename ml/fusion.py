
from datetime import datetime

from ml.knowledge_base import kb


class MultiModalFusion:
    """
    Combines image-based ML predictions and optional chemical-test
    results into a consolidated food-safety screening assessment.
    """

    def __init__(self):
        self.fusion_weights = {
            "image": 0.6,
            "chemical": 0.4
        }

    def fuse(self, image_result, chemical_result=None, food_category=None):
        """Generate a consolidated assessment and detailed report."""

        image_result = image_result or {}

        image_adulterated = image_result.get("is_adulterated", False)
        image_confidence = float(image_result.get("confidence", 0.0) or 0.0)
        image_adulterant = image_result.get("adulterant_detected")
        image_model = image_result.get("model_used", "unknown")

        chemical_adulterated = False
        chemical_confidence = 0.0
        chemical_adulterant = None
        chemical_model = None

        if chemical_result:
            chemical_adulterated = chemical_result.get("is_positive", False)
            chemical_confidence = float(
                chemical_result.get("confidence", 0.0) or 0.0
            )
            chemical_adulterant = chemical_result.get("adulterant_detected")
            chemical_model = chemical_result.get("model_used", "chemical_test")

        consolidated = self._determine_consolidated(
            image_adulterated,
            image_confidence,
            chemical_adulterated,
            chemical_confidence,
            image_adulterant,
            chemical_adulterant
        )

        adulterant = consolidated.get("possible_adulterant")

        health_assessment = None
        if adulterant and food_category:
            health_assessment = kb.assess_health_impact(
                adulterant,
                food_category
            )

        overall_confidence = self._calculate_overall_confidence(
            image_confidence,
            chemical_confidence,
            image_adulterated,
            chemical_adulterated
        )

        explanation = self._generate_explanation(
            image_result,
            chemical_result,
            consolidated,
            health_assessment,
            food_category
        )

        explanation_snapshot = self._generate_explanation_snapshot(
            image_result,
            chemical_result,
            consolidated,
            health_assessment,
            food_category
        )

        analysis_report = self._generate_analysis_report(
            image_result,
            chemical_result,
            consolidated,
            health_assessment,
            food_category,
            image_model,
            chemical_model,
            overall_confidence
        )

        return {
            "consolidated_assessment": consolidated["assessment"],
            "possible_adulterant": adulterant,
            "is_adulterated": consolidated["is_adulterated"],
            "risk_level": consolidated.get("risk_level", "unknown"),
            "health_impact": health_assessment,
            "recommended_action": (
                health_assessment.get("recommended_action")
                if health_assessment and health_assessment.get("has_info")
                else None
            ),
            "fusion_method": (
                "weighted_multi_modal" if chemical_result else "image_only"
            ),
            "image_confidence": image_confidence,
            "chemical_confidence": chemical_confidence,
            "overall_confidence": overall_confidence,
            "explanation": explanation,
            "analysis_report": analysis_report,
            "explanation_snapshot": explanation_snapshot,
            "image_result": image_result,
            "chemical_result": chemical_result
        }

    def _determine_consolidated(
        self,
        img_adul,
        img_conf,
        chem_adul,
        chem_conf,
        img_adul_ant,
        chem_adul_ant
    ):
        """Determine the combined screening assessment."""

        if img_adul and chem_adul:
            adulterant = chem_adul_ant or img_adul_ant

            return {
                "assessment": (
                    "POSITIVE SCREENING - Image and chemical test "
                    "both indicate possible adulteration"
                ),
                "is_adulterated": True,
                "possible_adulterant": adulterant,
                "risk_level": self._infer_risk_level(adulterant)
            }

        if img_adul and not chem_adul:
            if img_conf >= 0.7:
                return {
                    "assessment": (
                        "SUSPECTED - Image model indicates possible "
                        "adulteration; laboratory confirmation required"
                    ),
                    "is_adulterated": True,
                    "possible_adulterant": img_adul_ant,
                    "risk_level": self._infer_risk_level(img_adul_ant)
                }

            return {
                "assessment": (
                    "SUSPICIOUS - Low-confidence image screening result"
                ),
                "is_adulterated": False,
                "possible_adulterant": img_adul_ant,
                "risk_level": "medium"
            }

        if chem_adul and not img_adul:
            if chem_conf >= 0.7:
                return {
                    "assessment": (
                        "POSITIVE CHEMICAL SCREENING - "
                        "Laboratory confirmation may still be required"
                    ),
                    "is_adulterated": True,
                    "possible_adulterant": chem_adul_ant,
                    "risk_level": self._infer_risk_level(chem_adul_ant)
                }

            return {
                "assessment": (
                    "SUSPICIOUS - Chemical test indicates possible adulteration"
                ),
                "is_adulterated": False,
                "possible_adulterant": chem_adul_ant,
                "risk_level": "medium"
            }

        return {
            "assessment": (
                "NO VISUAL OR CHEMICAL INDICATORS DETECTED - "
                "This does not rule out adulteration"
            ),
            "is_adulterated": False,
            "possible_adulterant": None,
            "risk_level": "unknown"
        }

    def _infer_risk_level(self, adulterant_name):
        """Estimate risk category from the configured adulterant."""

        high_risk = [
            "metanil_yellow",
            "sudan_red",
            "sodium_hypochlorite",
            "detergent"
        ]

        medium_risk = [
            "hydrogen_peroxide",
            "urea",
            "papaya_seeds",
            "dried_papaya_seeds"
        ]

        low_risk = [
            "starch",
            "chickpea_flour",
            "food_colouring",
            "foreign_materials"
        ]

        if adulterant_name in high_risk:
            return "critical"

        if adulterant_name in medium_risk:
            return "high"

        if adulterant_name in low_risk:
            return "medium"

        return "unknown"

    def _calculate_overall_confidence(
        self,
        img_conf,
        chem_conf,
        img_adul,
        chem_adul
    ):
        """Calculate a weighted confidence score."""

        if chem_conf > 0:
            return round(
                self.fusion_weights["image"] * img_conf
                + self.fusion_weights["chemical"] * chem_conf,
                2
            )

        return round(img_conf, 2)

    def _generate_explanation(
        self,
        image_result,
        chemical_result,
        consolidated,
        health_assessment,
        food_category
    ):
        """Generate a detailed explanation of the screening result."""

        lines = []

        lines.append("=" * 60)
        lines.append("AI-ASSISTED EXPLANATION")
        lines.append("=" * 60)

        lines.append("")
        lines.append("PREDICTION SUMMARY")
        lines.append("-" * 40)

        prediction = image_result.get("prediction", "unknown")
        confidence = image_result.get("confidence", 0.0)

        lines.append(f"Food Category: {food_category or 'Unknown'}")
        lines.append(f"Model Prediction: {prediction.upper()}")
        lines.append(f"Model Confidence: {confidence:.1%}")

        lines.append("")
        lines.append("SCREENING ASSESSMENT")
        lines.append("-" * 40)
        lines.append(consolidated["assessment"])

        lines.append("")
        lines.append("PREDICTION VS CONFIRMATION")
        lines.append("-" * 40)

        if chemical_result:
            lines.append(
                "A chemical test result was supplied alongside the image prediction."
            )

            if chemical_result.get("is_positive"):
                lines.append(
                    "The supplied chemical test indicates a positive result."
                )
            else:
                lines.append(
                    "The supplied chemical test indicates a negative result."
                )
        else:
            lines.append(
                "This result is based on image-model screening only."
            )
            lines.append(
                "Image analysis cannot confirm the presence or identity "
                "of a chemical adulterant."
            )

        lines.append("")
        lines.append("POSSIBLE ADULTERANT")
        lines.append("-" * 40)

        possible_adulterant = consolidated.get("possible_adulterant")

        if possible_adulterant:
            lines.append(
                "Associated adulterant: "
                + possible_adulterant.replace("_", " ").title()
            )
            lines.append(
                "This is a possible or configured association, "
                "not chemical identification by the image model."
            )
        else:
            lines.append("No specific adulterant was identified.")

        lines.append("")
        lines.append("HEALTH IMPACT ASSESSMENT")
        lines.append("-" * 40)

        if health_assessment and health_assessment.get("has_info"):
            lines.append(
                f"Adulterant: {health_assessment.get('adulterant', 'N/A')}"
            )
            lines.append(
                f"Health Effects: {health_assessment.get('health_effects', 'N/A')}"
            )
            lines.append(
                f"Risk Level: {health_assessment.get('risk_level', 'unknown').title()}"
            )
            lines.append(
                "Recommended Action: "
                + str(health_assessment.get("recommended_action", "N/A"))
            )
            lines.append(
                f"Source: {health_assessment.get('source', 'Literature review')}"
            )
        else:
            lines.append(
                "No specific health information is available "
                "for this screening result."
            )

        lines.append("")
        lines.append("RECOMMENDATION")
        lines.append("-" * 40)

        if chemical_result and chemical_result.get("is_positive"):
            lines.append(
                "Treat the positive test as a screening result and "
                "seek appropriate laboratory confirmation."
            )
        elif image_result.get("is_adulterated"):
            lines.append(
                "The image model flagged the sample. Consider "
                "laboratory testing before drawing a conclusion."
            )
        else:
            lines.append(
                "No indicators were detected by the available screening. "
                "This does not guarantee that the food is free from adulterants."
            )

        lines.append("")
        lines.append(
            "This application provides preliminary screening, "
            "not a certified food-safety laboratory result."
        )

        lines.append("=" * 60)
        lines.append("END OF EXPLANATION")
        lines.append("=" * 60)

        return "\n".join(lines)

    def _generate_explanation_snapshot(
        self,
        image_result,
        chemical_result,
        consolidated,
        health_assessment,
        food_category
    ):
        """Generate a short explanation for database storage."""

        prediction = image_result.get("prediction", "unknown")
        confidence = image_result.get("confidence", 0.0)

        lines = [
            f"Prediction: {prediction.upper()} ({confidence:.1%} confidence)",
            f"Category: {food_category or 'Unknown'}",
            f"Assessment: {consolidated['assessment']}"
        ]

        adulterant = consolidated.get("possible_adulterant")

        if adulterant:
            lines.append(
                f"Possible adulterant: {adulterant.replace('_', ' ').title()}"
            )

        if health_assessment and health_assessment.get("has_info"):
            lines.append(
                f"Risk: {health_assessment.get('risk_level', 'unknown').title()}"
            )

        if chemical_result:
            lines.append("Chemical test: Supplied")
        else:
            lines.append("Chemical test: Not supplied")

        return " | ".join(lines)[:500]

    def _generate_analysis_report(
        self,
        image_result,
        chemical_result,
        consolidated,
        health_assessment,
        food_category,
        image_model,
        chemical_model,
        overall_confidence
    ):
        """Generate a detailed downloadable analysis report."""

        report_parts = []

        adulterant = consolidated.get("possible_adulterant")

        report_parts.append("=" * 70)
        report_parts.append("FOOD ADULTERATION DETECTION ANALYSIS REPORT")
        report_parts.append("=" * 70)

        report_parts.append("")
        report_parts.append(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        report_parts.append(f"Food Category: {food_category or 'Unknown'}")

        report_parts.append("")
        report_parts.append("-" * 70)
        report_parts.append("SCREENING RESULTS")
        report_parts.append("-" * 70)

        report_parts.append(
            f"Assessment: {consolidated.get('assessment', 'Unknown')}"
        )
        report_parts.append(
            f"Possible Adulterant: "
            f"{adulterant.replace('_', ' ').title() if adulterant else 'Not identified'}"
        )
        report_parts.append(
            f"Risk Level: {consolidated.get('risk_level', 'unknown').title()}"
        )
        report_parts.append(
            f"Overall Confidence: {overall_confidence:.1%}"
        )

        report_parts.append("")
        report_parts.append("IMAGE MODEL RESULTS")
        report_parts.append("-" * 70)

        report_parts.append(f"Primary Model: {image_model}")
        report_parts.append(
            f"Prediction: {image_result.get('prediction', 'unknown')}"
        )
        report_parts.append(
            f"Confidence: {image_result.get('confidence', 0.0):.1%}"
        )

        report_parts.append("")
        report_parts.append("CHEMICAL TEST RESULTS")
        report_parts.append("-" * 70)

        if chemical_result:
            report_parts.append(f"Test Type: {chemical_result.get('test_type', 'N/A')}")
            report_parts.append(
                f"Result: {chemical_result.get('result_value', 'N/A')}"
            )
            report_parts.append(
                f"Test Model: {chemical_model or 'User supplied'}"
            )
            report_parts.append(
                f"Confidence: {chemical_result.get('confidence', 0.0):.1%}"
            )
        else:
            report_parts.append("No chemical test was supplied.")
            report_parts.append(
                "The assessment is based on image screening only."
            )

        report_parts.append("")
        report_parts.append("HEALTH IMPACT ASSESSMENT")
        report_parts.append("-" * 70)

        if health_assessment and health_assessment.get("has_info"):
            report_parts.append(
                f"Adulterant: {health_assessment.get('adulterant', 'N/A')}"
            )
            report_parts.append(
                f"Health Effects: {health_assessment.get('health_effects', 'N/A')}"
            )
            report_parts.append(
                f"Risk Level: {health_assessment.get('risk_level', 'unknown')}"
            )
            report_parts.append(
                "Recommended Action: "
                + str(health_assessment.get("recommended_action", "N/A"))
            )
            report_parts.append(
                f"Source: {health_assessment.get('source', 'Literature review')}"
            )
        else:
            report_parts.append(
                "No specific health information available."
            )

        report_parts.append("")
        report_parts.append("IMPORTANT LIMITATIONS")
        report_parts.append("-" * 70)
        report_parts.append(
            "Image-based machine learning provides preliminary visual screening."
        )
        report_parts.append(
            "It cannot independently identify or confirm chemical adulterants."
        )
        report_parts.append(
            "Laboratory testing is required for definitive confirmation."
        )

        report_parts.append("")
        report_parts.append("=" * 70)
        report_parts.append("END OF REPORT")
        report_parts.append("=" * 70)

        return "\n".join(report_parts)

    def fusion_method_label(self, chemical_result):
        """Return the fusion method label."""

        if chemical_result:
            return "weighted_multi_modal"

        return "image_only"


# Global fusion instance
fusion = MultiModalFusion()

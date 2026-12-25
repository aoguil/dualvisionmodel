"""Read-only Fusion assembly export. Native length units are cm, angles radians."""
from pathlib import Path
import json
import zipfile
import traceback
import adsk.core
import adsk.fusion

handlers = []
folder = Path(__file__).with_name("export")


def attr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def array(obj):
    return obj.asArray() if obj else None


def bounds(obj):
    bb = attr(obj, "preciseBoundingBox") or obj.boundingBox
    return [array(bb.minPoint), array(bb.maxPoint)]


def log(msg):
    with (folder / "progress.txt").open("a") as f:
        print(msg, file=f)


def joint(j):
    motion = j.jointMotion
    limits = attr(motion, "rotationLimits")
    return dict(name=j.name, kind=j.objectType, suppressed=j.isSuppressed,
                context=attr(j.assemblyContext, "fullPathName"),
                parts=[attr(o, "fullPathName") for o in (j.occurrenceOne,j.occurrenceTwo)],
                motion=motion.objectType, axis=array(attr(motion, "rotationAxisVector")),
                angle=attr(motion, "rotationValue"), locked=attr(j,"isLocked"),
                frame=array(attr(j, "geometryOneTransform") or attr(j, "transform")),
                other=array(attr(j, "geometryTwoTransform")),
                limits={key:attr(limits,key) for key in ("minimumValue","maximumValue",
                        "isMinimumValueEnabled","isMaximumValueEnabled")} if limits else None)


def export(design):
    root = design.rootComponent
    out = dict(document=design.parentDocument.name, length="cm", angle="rad",
               version=attr(design.parentDocument.dataFile, "versionNumber"),
               occurrences=[], joints=[], groups=[], errors=[])
    for j in list(root.allJoints) + list(root.allAsBuiltJoints):
        try:
            out["joints"].append(joint(j))
        except Exception:
            out["errors"].append(traceback.format_exc())
    for g in root.allRigidGroups:
        out["groups"].append(dict(name=g.name, parts=[o.fullPathName for o in g.occurrences]))
    for o in root.allOccurrences:
        out["occurrences"].append(dict(path=o.fullPathName, name=o.component.name,
            transform=array(o.transform2), bounds=bounds(o), visible=o.isVisible,
            grounded=attr(o,"isGrounded"), bodies=o.component.bRepBodies.count))
    (folder/"assembly.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    log(("occurrences",len(out["occurrences"]),"joints",len(out["joints"])))
    for i,o in enumerate(root.allOccurrences):
        bodies=[]
        for body in o.component.bRepBodies:
            try:
                calc=body.meshManager.createMeshCalculator()
                calc.surfaceTolerance=.003
                mesh=calc.calculate()
                cylinders=[]
                for face in body.faces:
                    c=adsk.core.Cylinder.cast(face.geometry)
                    if c and c.radius>.15:
                        cylinders.append([c.radius,array(c.origin),array(c.axis),face.area])
                bodies.append(dict(name=body.name, visible=body.isVisible, bounds=bounds(body),
                                   vertices=list(mesh.nodeCoordinatesAsDouble),
                                   indices=list(mesh.nodeIndices), cylinders=cylinders))
            except Exception:
                log((o.fullPathName,traceback.format_exc()))
        (folder/f"{i}.json").write_text(json.dumps(bodies))
    log("DONE")


def parts(app, archive):
    mgr=app.importManager
    graph=json.loads(archive.read("DesignDescription.json"))["designDescription"]["designGraphs"][0]
    for spec in graph["designObjects"]:
        if spec["references"]:
            continue
        path=folder/(str(spec["id"])+".f3d")
        path.write_bytes(archive.read(spec["relativePath"]))
        doc=None
        try:
            doc=mgr.importToNewDocument(mgr.createFusionArchiveImportOptions(str(path)))
            root=adsk.fusion.Design.cast(doc.products.itemByProductType("DesignProductType")).rootComponent
            bodies=[]
            for body in root.bRepBodies:
                calc=body.meshManager.createMeshCalculator()
                calc.surfaceTolerance=.003
                mesh=calc.calculate()
                bodies.append(dict(name=body.name,visible=body.isVisible,bounds=bounds(body),
                    vertices=list(mesh.nodeCoordinatesAsDouble),indices=list(mesh.nodeIndices)))
            path.with_suffix(".json").write_text(json.dumps(bodies))
            log((spec["friendlyName"],len(bodies),root.allOccurrences.count))
        except Exception:
            log(traceback.format_exc())
        finally:
            if doc:
                doc.close(False)


def extract():
    try:
        app=adsk.core.Application.get()
        cfg=Path(__file__).with_name("source.json")
        if cfg.exists():
            with zipfile.ZipFile(Path.home()/"Desktop/LEDdesign/assembly_base_v3.f3z") as archive:
                root=json.loads(archive.read("DesignDescription.json"))["designDescription"]["designGraphs"][0]["designObjects"][0]
                try:
                    doc=app.documents.open(app.data.findFileById(root["about"]))
                except Exception:
                    log(traceback.format_exc())
                    parts(app,archive)
                    log("PARTS DONE")
                    return
        else:
            doc=app.activeDocument
        log(doc.name)
        export(adsk.fusion.Design.cast(doc.products.itemByProductType("DesignProductType")))
    except Exception:
        log(traceback.format_exc())


class Ready(adsk.core.ApplicationEventHandler):
    def notify(self,args):
        extract()


def run(context):
    folder.mkdir(exist_ok=True)
    log("starting")
    app=adsk.core.Application.get()
    if app.isStartupComplete:
        extract()
    else:
        h=Ready()
        handlers.append(h)
        app.startupCompleted.add(h)


def stop(context):
    handlers.clear()

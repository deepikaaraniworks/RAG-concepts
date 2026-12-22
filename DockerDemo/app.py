from fastapi import FastAPI, HTTPException  # type: ignore[import-not-found]

from pydantic import BaseModel

app = FastAPI()

# Pydantic Model
class Student(BaseModel):
    name: str
    age: int
    email: str


# PATCH Model
class StudentUpdate(BaseModel):
    name: str | None = None
    age: int | None = None
    email: str | None = None


# Temporary student database
students = {
    1: {"name": "John", "age": 22, "email": "john@gmail.com"},
    2: {"name": "David", "age": 23, "email": "david@gmail.com"},
    3: {"name": "Smith", "age": 24, "email": "smith@gmail.com"}
}


# HOME
@app.get("/")
def home():
    return {"message": "Welcome to FastAPI"}


# GET - Get all students
@app.get("/students")
def get_students():
    return students


# GET - Get student by ID
@app.get("/students/{student_id}")
def get_student(student_id: int):

    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")

    return {
        "student_id": student_id,
        "student_details": students[student_id]
    }


# POST - Add new student
@app.post("/students")
def add_student(student_id: int, student: Student):

    if student_id in students:
        raise HTTPException(status_code=409, detail="Student already exists")

    students[student_id] = student.model_dump()

    return {
        "message": "Student added successfully",
        "student_id": student_id,
        "student_details": student
    }


# PUT - Update student
@app.put("/students/{student_id}")
def update_student(student_id: int, student: Student):

    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")

    students[student_id] = student.model_dump()

    return {
        "message": "Student updated successfully",
        "student_id": student_id,
        "student_details": student
    }


# PATCH - Partially update student
@app.patch("/students/{student_id}")
def patch_student(student_id: int, student: StudentUpdate):

    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")

    update_data = student.model_dump(exclude_unset=True)

    students[student_id].update(update_data)

    return {
        "message": "Student partially updated successfully",
        "student_id": student_id,
        "student_details": students[student_id]
    }


# DELETE - Delete student
@app.delete("/students/{student_id}")
def delete_student(student_id: int):

    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")

    del students[student_id]

    return {
        "message": "Student deleted successfully",
        "student_id": student_id
    }